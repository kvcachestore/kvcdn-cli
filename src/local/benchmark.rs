use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Tensor};

use crate::cli::BenchmarkArgs;
use crate::core::output::{atomic_write, resolve_output_path};
use crate::local::kv_io;
use crate::local::tokenize::{context_of_length, encode};
use crate::models::engine::{load_model, load_model_on, resolve_revision};
use crate::models::{KVCache, ModelConfig};

/// Dtype used for both the model and its KV caches in benchmark runs.
const MODEL_DTYPE: DType = DType::F16;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

#[derive(Debug, Clone, PartialEq)]
struct BenchmarkRow {
    tokens: usize,
    prefill_s: f64,
    kv_attn_s: f64,
    kv_mb: f64,
    prefill_gflops: f64,
    speedup_compute: f64,
    artifact_load_s: Option<f64>,
    resident_step_s: Option<f64>,
    speedup_e2e: Option<f64>,
    context_source: Option<&'static str>,
}

fn speedup(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

fn csv_header(artifact_mode: bool) -> &'static str {
    if artifact_mode {
        "tokens,prefill_s,kv_attn_s,kv_mb,prefill_gflops,speedup_compute,artifact_load_s,resident_step_s,speedup_e2e,context_source"
    } else {
        "tokens,prefill_s,kv_attn_s,kv_mb,prefill_gflops,speedup_compute"
    }
}

fn csv_row(row: &BenchmarkRow, artifact_mode: bool) -> String {
    let base = format!(
        "{},{:.4},{:.5},{:.2},{:.1},{:.2}",
        row.tokens,
        row.prefill_s,
        row.kv_attn_s,
        row.kv_mb,
        row.prefill_gflops,
        row.speedup_compute
    );
    if !artifact_mode {
        return base;
    }
    let load = row
        .artifact_load_s
        .expect("artifact mode requires artifact_load_s");
    let step = row
        .resident_step_s
        .expect("artifact mode requires resident_step_s");
    let e2e = row.speedup_e2e.expect("artifact mode requires speedup_e2e");
    format!(
        "{base},{load:.5},{step:.5},{e2e:.2},{}",
        row.context_source
            .expect("artifact mode requires context_source")
    )
}

/// Validate sidecar metadata before any model work or timing; returns the
/// context source to record in the CSV row.
fn validate_artifact(artifact: &kv_io::KVArtifact, model_name: &str) -> Result<&'static str> {
    if artifact.artifact_kind != kv_io::default_artifact_kind() {
        anyhow::bail!(
            "--artifact requires a base artifact, got artifact_kind {}",
            artifact.artifact_kind
        );
    }
    if artifact.quantized {
        anyhow::bail!("--artifact requires an unquantized KV artifact");
    }
    if artifact.model_name != model_name {
        anyhow::bail!(
            "artifact model {} does not match --model {}",
            artifact.model_name,
            model_name
        );
    }
    let num_tokens = artifact.num_tokens;
    if num_tokens == 0 {
        anyhow::bail!("artifact contains zero tokens");
    }
    match &artifact.tokens {
        Some(tokens) if tokens.len() == num_tokens => Ok("artifact_tokens"),
        Some(tokens) => anyhow::bail!(
            "artifact has {} tokens but sidecar reports {num_tokens}",
            tokens.len()
        ),
        None => Ok("synthetic"),
    }
}

/// Check that a cache loaded from disk can actually be consumed by this model.
///
/// KV caches hold `num_key_value_heads` heads (not the `num_attention_heads`
/// query heads used by `approx_prefill_flops`), shaped
/// `(batch, kv_heads, tokens, head_dim)` per layer. All failures include the
/// expected and actual value.
fn validate_loaded_cache(
    cache: &KVCache,
    cfg: &ModelConfig,
    tokens: usize,
    expected_dtype: DType,
) -> Result<()> {
    if cache.len() != cfg.num_hidden_layers {
        anyhow::bail!(
            "artifact layer count mismatch: expected {}, got {}",
            cfg.num_hidden_layers,
            cache.len()
        );
    }
    if cache.is_empty() {
        anyhow::bail!(
            "artifact has no KV layers; expected {}",
            cfg.num_hidden_layers
        );
    }
    for (layer, (k, v)) in cache.iter().enumerate() {
        for (name, tensor) in [("key", k), ("value", v)] {
            let dims = tensor.dims();
            if dims.len() != 4 {
                anyhow::bail!(
                    "artifact layer {layer} {name} rank mismatch: expected 4 (batch, kv_heads, tokens, head_dim), got {dims:?}"
                );
            }
            if tensor.dtype() != expected_dtype {
                anyhow::bail!(
                    "artifact layer {layer} {name} dtype mismatch: expected {expected_dtype:?}, got {:?}",
                    tensor.dtype()
                );
            }
            if dims[1] != cfg.num_key_value_heads {
                anyhow::bail!(
                    "artifact layer {layer} {name} KV-head mismatch: expected {} ({} attention heads), got {}",
                    cfg.num_key_value_heads,
                    cfg.num_attention_heads,
                    dims[1]
                );
            }
            if dims[2] != tokens {
                anyhow::bail!(
                    "artifact layer {layer} {name} token count mismatch: expected {tokens}, got {}",
                    dims[2]
                );
            }
            if dims[3] != cfg.head_dim {
                anyhow::bail!(
                    "artifact layer {layer} {name} head dim mismatch: expected {}, got {}",
                    cfg.head_dim,
                    dims[3]
                );
            }
        }
    }
    Ok(())
}

fn device_synchronize(device: &candle_core::Device) -> Result<()> {
    use candle_core::backend::BackendDevice;
    match device {
        candle_core::Device::Cpu => Ok(()),
        candle_core::Device::Cuda(dev) => dev.synchronize().map_err(|e| anyhow::anyhow!(e)),
        candle_core::Device::Metal(dev) => dev.synchronize().map_err(|e| anyhow::anyhow!(e)),
    }
}

fn approx_prefill_flops(tokens: usize, cfg: &ModelConfig) -> f64 {
    // Count trainable parameters the same way kvstore does.
    let hidden = cfg.hidden_size as f64;
    let intermediate = cfg.intermediate_size as f64;
    let vocab = cfg.vocab_size as f64;
    let layers = cfg.num_hidden_layers as f64;
    let d_model = cfg.hidden_size as f64;
    let n_heads = cfg.num_attention_heads as f64;
    let _kv_heads = cfg.num_key_value_heads as f64;
    let head_dim = cfg.head_dim as f64;

    let embed = vocab * hidden;
    // Each transformer layer: attention q/k/v/o projections + MLP gate/up/down.
    let attn_proj = 4.0 * hidden * (n_heads * head_dim);
    let mlp = 2.0 * hidden * intermediate + hidden * intermediate;
    let layer_params = attn_proj + mlp;
    let lm_head = embed;
    let norm = hidden; // final layer norm (negligible, but kept for completeness)
    let n_params = embed + layers * layer_params + lm_head + norm;

    let n = tokens as f64;
    let dense = 2.0 * n_params * n;
    let attn = 2.0 * layers * n * n * d_model;
    dense + attn
}

fn time_full_prefill(
    bundle: &mut crate::models::engine::ModelBundle,
    tokens: &[u32],
    reps: usize,
) -> Result<f64> {
    let input = Tensor::new(tokens, &bundle.device)?.unsqueeze(0)?;
    // Warmup.
    bundle.model.clear_kv_cache();
    let _ = bundle.model.forward(&input, 0)?;
    device_synchronize(&bundle.device)?;

    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        bundle.model.clear_kv_cache();
        device_synchronize(&bundle.device)?;
        let start = Instant::now();
        let _ = bundle.model.forward(&input, 0)?;
        device_synchronize(&bundle.device)?;
        times.push(start.elapsed().as_secs_f64());
    }
    Ok(median(times))
}

/// One forward step over a resident KV cache (single continuation token).
fn one_resident_step(
    bundle: &mut crate::models::engine::ModelBundle,
    ctx_len: usize,
) -> Result<()> {
    let input = Tensor::new(&[0u32], &bundle.device)?.unsqueeze(0)?;
    let _ = bundle.model.forward(&input, ctx_len)?;
    Ok(())
}

fn time_kv_continuation(
    bundle: &mut crate::models::engine::ModelBundle,
    ctx_tokens: &[u32],
    reps: usize,
) -> Result<f64> {
    // Build a fresh resident cache for each rep.
    let ctx_input = Tensor::new(ctx_tokens, &bundle.device)?.unsqueeze(0)?;

    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        bundle.model.clear_kv_cache();
        let _ = bundle.model.forward(&ctx_input, 0)?;
        let cache = bundle.model.get_kv_cache()?;

        // Warmup on a copy of the resident cache.
        bundle.model.set_kv_cache(cache.clone())?;
        one_resident_step(bundle, ctx_tokens.len())?;
        device_synchronize(&bundle.device)?;

        bundle.model.set_kv_cache(cache)?;
        device_synchronize(&bundle.device)?;
        let start = Instant::now();
        one_resident_step(bundle, ctx_tokens.len())?;
        device_synchronize(&bundle.device)?;
        times.push(start.elapsed().as_secs_f64());
    }
    Ok(median(times))
}

/// Time the real disk-load path for an unquantized KV artifact.
fn time_artifact_load(
    path: &Path,
    bundle: &mut crate::models::engine::ModelBundle,
    reps: usize,
) -> Result<(KVCache, kv_io::KVArtifact, f64)> {
    let _ = kv_io::load_kv(path, &bundle.device)?; // warmup
    device_synchronize(&bundle.device)?;
    let mut times = Vec::with_capacity(reps);
    let mut last = None;
    for _ in 0..reps {
        let start = Instant::now();
        let loaded = kv_io::load_kv(path, &bundle.device)?;
        device_synchronize(&bundle.device)?;
        times.push(start.elapsed().as_secs_f64());
        last = Some(loaded);
    }
    let (cache, artifact) = last.expect("reps >= 1");
    Ok((cache, artifact, median(times)))
}

pub fn run(args: BenchmarkArgs) -> Result<()> {
    let revision = resolve_revision(args.model_selection.revision.as_deref());
    let reps = args.reps.max(1);
    let artifact_mode = args.artifact.is_some();

    // Validate the artifact before loading (and possibly downloading) a model,
    // so bad paths and incompatible metadata fail without that cost.
    let artifact_input = if let Some(path) = &args.artifact {
        // Defensive runtime check; Clap also rejects these combinations at parse time.
        if args.lengths.is_some() || args.context_source.context_file.is_some() {
            anyhow::bail!("--artifact cannot be combined with --lengths or --context-file");
        }
        let artifact_meta = kv_io::read_kv_metadata(path)?;
        // Reject deltas immediately, before any model or artifact timing.
        if artifact_meta.artifact_kind != kv_io::default_artifact_kind() {
            anyhow::bail!(
                "--artifact requires a base artifact, got artifact_kind {}",
                artifact_meta.artifact_kind
            );
        }
        let context_source = validate_artifact(&artifact_meta, &args.model_selection.model)?;
        Some((path, artifact_meta, context_source))
    } else {
        None
    };

    let mut bundle = if let Some(device) = args.device {
        load_model_on(&args.model_selection.model, &revision, MODEL_DTYPE, device)?
    } else {
        load_model(&args.model_selection.model, &revision, MODEL_DTYPE)?
    };

    let cfg = bundle.model.config().clone();
    let kv_heads = cfg.num_key_value_heads as f64;
    let head_dim = cfg.head_dim as f64;
    // Bytes per token: K + V for every layer, using the validated cache dtype.
    let bytes_per_tok = 2.0
        * cfg.num_hidden_layers as f64
        * kv_heads
        * head_dim
        * MODEL_DTYPE.size_in_bytes() as f64;

    let mut rows: Vec<BenchmarkRow> = Vec::new();

    if let Some((path, artifact_meta, context_source)) = artifact_input {
        let len = artifact_meta.num_tokens;
        let ctx_tokens = match &artifact_meta.tokens {
            // Length equality was checked by validate_artifact.
            Some(tokens) => tokens.clone(),
            None => context_of_length(&bundle.tokenizer, len)?,
        };

        // Load once and check layout/dtype before starting any timing.
        let (validation_cache, _) = kv_io::load_kv(Path::new(path), &bundle.device)?;
        validate_loaded_cache(&validation_cache, &cfg, len, MODEL_DTYPE)?;
        drop(validation_cache);

        let prefill_s = time_full_prefill(&mut bundle, &ctx_tokens, reps)?;
        let kv_attn_s = time_kv_continuation(&mut bundle, &ctx_tokens, reps)?;
        let (cache, loaded_artifact, artifact_load_s) =
            time_artifact_load(Path::new(path), &mut bundle, reps)?;
        // Defensive re-check of the exact cache used for the resident step.
        if loaded_artifact.artifact_kind != kv_io::default_artifact_kind() {
            anyhow::bail!(
                "--artifact requires a base artifact, got artifact_kind {}",
                loaded_artifact.artifact_kind
            );
        }
        validate_loaded_cache(&cache, &cfg, len, MODEL_DTYPE)?;

        // Time one continuation step against the cache loaded from disk, with a
        // fresh clone per rep (mirroring time_kv_continuation).
        bundle.model.set_kv_cache(cache.clone())?;
        one_resident_step(&mut bundle, len)?;
        device_synchronize(&bundle.device)?;
        let mut times = Vec::with_capacity(reps);
        for _ in 0..reps {
            bundle.model.set_kv_cache(cache.clone())?;
            device_synchronize(&bundle.device)?;
            let start = Instant::now();
            one_resident_step(&mut bundle, len)?;
            device_synchronize(&bundle.device)?;
            times.push(start.elapsed().as_secs_f64());
        }
        let resident_step_s = median(times);
        // e2e divides independently computed medians (full prefill vs. load +
        // one resident step), per the benchmark spec; it is not the median of
        // per-repetition ratios.
        let speedup_e2e = speedup(prefill_s, artifact_load_s + resident_step_s);

        rows.push(BenchmarkRow {
            tokens: len,
            prefill_s,
            kv_attn_s,
            kv_mb: (len as f64) * bytes_per_tok / 1e6,
            prefill_gflops: approx_prefill_flops(len, &cfg) / 1e9,
            speedup_compute: speedup(prefill_s, kv_attn_s),
            artifact_load_s: Some(artifact_load_s),
            resident_step_s: Some(resident_step_s),
            speedup_e2e: Some(speedup_e2e),
            context_source: Some(context_source),
        });
    } else {
        let context_text = if let Some(path) = &args.context_source.context_file {
            Some(
                fs::read_to_string(path)
                    .with_context(|| format!("reading context file {path:?}"))?,
            )
        } else {
            None
        };

        let lengths = args.lengths.clone().unwrap_or_else(|| {
            vec![255, 485, 945, 1888, 3774]
                .into_iter()
                .take_while(|&l| l <= 4096)
                .collect()
        });

        for &len in &lengths {
            let ctx_tokens = if let Some(text) = &context_text {
                encode(&bundle.tokenizer, text, true)?
                    .into_iter()
                    .cycle()
                    .take(len)
                    .collect::<Vec<_>>()
            } else {
                context_of_length(&bundle.tokenizer, len)?
            };
            let prefill_s = time_full_prefill(&mut bundle, &ctx_tokens, reps)?;
            let kv_attn_s = time_kv_continuation(&mut bundle, &ctx_tokens, reps)?;
            rows.push(BenchmarkRow {
                tokens: len,
                prefill_s,
                kv_attn_s,
                kv_mb: (len as f64) * bytes_per_tok / 1e6,
                prefill_gflops: approx_prefill_flops(len, &cfg) / 1e9,
                speedup_compute: speedup(prefill_s, kv_attn_s),
                artifact_load_s: None,
                resident_step_s: None,
                speedup_e2e: None,
                context_source: None,
            });
        }
    }

    let output_path = resolve_output_path(
        "benchmark",
        &args.model_selection.model,
        &args.output,
        "csv",
    )?;
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    atomic_write(&output_path, |file| {
        use std::io::Write;
        writeln!(file, "{}", csv_header(artifact_mode))?;
        for r in &rows {
            writeln!(file, "{}", csv_row(r, artifact_mode))?;
        }
        Ok(())
    })
    .with_context(|| format!("writing {}", output_path.display()))?;

    println!(
        "device={:?}  model={}",
        bundle.device, args.model_selection.model
    );
    println!("benchmark CSV: {}", output_path.display());
    if artifact_mode {
        println!(
            "{:>8}  {:>10}  {:>12}  {:>8}  {:>14}  {:>15}  {:>16}  {:>16}  {:>12}  {:>16}",
            "tokens",
            "prefill_s",
            "kv_attn_s",
            "kv_mb",
            "prefill_gflops",
            "speedup_compute",
            "artifact_load_s",
            "resident_step_s",
            "speedup_e2e",
            "context_source"
        );
    } else {
        println!(
            "{:>8}  {:>10}  {:>12}  {:>8}  {:>14}  {:>15}",
            "tokens", "prefill_s", "kv_attn_s", "kv_mb", "prefill_gflops", "speedup_compute"
        );
    }
    for r in &rows {
        if artifact_mode {
            println!(
                "{:>8}  {:>10.4}  {:>12.5}  {:>8.2}  {:>14.1}  {:>15.2}x  {:>16.5}  {:>16.5}  {:>12.2}x  {:>16}",
                r.tokens,
                r.prefill_s,
                r.kv_attn_s,
                r.kv_mb,
                r.prefill_gflops,
                r.speedup_compute,
                r.artifact_load_s
                    .expect("artifact mode requires artifact_load_s"),
                r.resident_step_s
                    .expect("artifact mode requires resident_step_s"),
                r.speedup_e2e.expect("artifact mode requires speedup_e2e"),
                r.context_source
                    .expect("artifact mode requires context_source")
            );
        } else {
            println!(
                "{:>8}  {:>10.4}  {:>12.5}  {:>8.2}  {:>14.1}  {:>15.2}x",
                r.tokens, r.prefill_s, r.kv_attn_s, r.kv_mb, r.prefill_gflops, r.speedup_compute
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn speedup_handles_zero_denominator() {
        assert_eq!(speedup(1.0, 0.0), 0.0);
        assert_eq!(speedup(10.0, 2.5), 4.0);
    }

    #[test]
    fn csv_header_modes() {
        assert_eq!(
            csv_header(false),
            "tokens,prefill_s,kv_attn_s,kv_mb,prefill_gflops,speedup_compute"
        );
        assert_eq!(
            csv_header(true),
            "tokens,prefill_s,kv_attn_s,kv_mb,prefill_gflops,speedup_compute,artifact_load_s,resident_step_s,speedup_e2e,context_source"
        );
    }

    fn sample_row() -> BenchmarkRow {
        BenchmarkRow {
            tokens: 100,
            prefill_s: 1.0,
            kv_attn_s: 0.5,
            kv_mb: 2.0,
            prefill_gflops: 3.0,
            speedup_compute: 2.0,
            artifact_load_s: None,
            resident_step_s: None,
            speedup_e2e: None,
            context_source: None,
        }
    }

    #[test]
    fn csv_row_legacy_has_six_fields() {
        let line = csv_row(&sample_row(), false);
        assert_eq!(line.split(',').count(), 6, "unexpected row: {line}");
    }

    #[test]
    fn csv_row_artifact_has_ten_fields() {
        let mut row = sample_row();
        row.artifact_load_s = Some(0.25);
        row.resident_step_s = Some(0.25);
        row.speedup_e2e = Some(speedup(row.prefill_s, 0.25 + 0.25));
        row.context_source = Some("synthetic");
        let line = csv_row(&row, true);
        let fields: Vec<&str> = line.split(',').collect();
        assert_eq!(fields.len(), 10, "unexpected row: {line}");
        assert!(line.contains("synthetic"), "unexpected row: {line}");
        assert_eq!(fields[8], "2.00", "unexpected e2e speedup: {line}");
    }

    fn sample_artifact() -> kv_io::KVArtifact {
        kv_io::KVArtifact {
            phase: None,
            model_name: "test-model".to_string(),
            num_layers: 2,
            num_tokens: 8,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            nbytes: 1024,
            quantized: false,
            prompt: None,
            tokens: Some(vec![1, 2, 3, 4, 5, 6, 7, 8]),
            prefix_hashes: None,
            certificate: None,
            base_digest: None,
            artifact_kind: kv_io::default_artifact_kind(),
        }
    }

    #[test]
    fn validate_artifact_rejects_delta_kind() {
        let mut artifact = sample_artifact();
        artifact.artifact_kind = "delta".to_string();
        let err = validate_artifact(&artifact, "test-model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("base artifact"), "{err}");
        assert!(err.contains("delta"), "{err}");
    }

    #[test]
    fn validate_artifact_rejects_quantized() {
        let mut artifact = sample_artifact();
        artifact.quantized = true;
        let err = validate_artifact(&artifact, "test-model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("unquantized"), "{err}");
    }

    #[test]
    fn validate_artifact_rejects_model_mismatch() {
        let artifact = sample_artifact();
        let err = validate_artifact(&artifact, "other-model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match --model other-model"), "{err}");
    }

    #[test]
    fn validate_artifact_rejects_zero_tokens() {
        let mut artifact = sample_artifact();
        artifact.num_tokens = 0;
        artifact.tokens = None;
        let err = validate_artifact(&artifact, "test-model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("zero tokens"), "{err}");
    }

    #[test]
    fn validate_artifact_rejects_token_length_mismatch() {
        let mut artifact = sample_artifact();
        artifact.tokens = Some(vec![1, 2, 3]);
        let err = validate_artifact(&artifact, "test-model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("3 tokens but sidecar reports 8"), "{err}");
    }

    #[test]
    fn validate_artifact_uses_artifact_tokens() {
        assert_eq!(
            validate_artifact(&sample_artifact(), "test-model").unwrap(),
            "artifact_tokens"
        );
    }

    #[test]
    fn validate_artifact_falls_back_to_synthetic() {
        let mut artifact = sample_artifact();
        artifact.tokens = None;
        assert_eq!(
            validate_artifact(&artifact, "test-model").unwrap(),
            "synthetic"
        );
    }

    fn sample_cfg() -> ModelConfig {
        ModelConfig {
            vocab_size: 100,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 8,
            num_key_value_heads: 2,
        }
    }

    fn sample_cache(tokens: usize, dtype: DType) -> KVCache {
        let dev = Device::Cpu;
        (0..sample_cfg().num_hidden_layers)
            .map(|_| {
                (
                    Tensor::zeros((1, 2, tokens, 8), dtype, &dev).unwrap(),
                    Tensor::zeros((1, 2, tokens, 8), dtype, &dev).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn validate_loaded_cache_accepts_matching_cache() {
        validate_loaded_cache(&sample_cache(8, MODEL_DTYPE), &sample_cfg(), 8, MODEL_DTYPE)
            .unwrap();
    }

    #[test]
    fn validate_loaded_cache_rejects_layer_mismatch() {
        let mut cache = sample_cache(8, MODEL_DTYPE);
        cache.pop();
        let err = validate_loaded_cache(&cache, &sample_cfg(), 8, MODEL_DTYPE)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer count mismatch: expected 2, got 1"),
            "{err}"
        );
    }

    #[test]
    fn validate_loaded_cache_rejects_token_mismatch() {
        let err =
            validate_loaded_cache(&sample_cache(4, MODEL_DTYPE), &sample_cfg(), 8, MODEL_DTYPE)
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("token count mismatch: expected 8, got 4"),
            "{err}"
        );
    }

    #[test]
    fn validate_loaded_cache_rejects_dtype_mismatch() {
        let err =
            validate_loaded_cache(&sample_cache(8, DType::F32), &sample_cfg(), 8, MODEL_DTYPE)
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("dtype mismatch: expected F16, got F32"),
            "{err}"
        );
    }

    #[test]
    fn validate_loaded_cache_rejects_head_layout_mismatch() {
        let dev = Device::Cpu;
        let cache = vec![(
            Tensor::zeros((1, 4, 8, 8), MODEL_DTYPE, &dev).unwrap(),
            Tensor::zeros((1, 4, 8, 8), MODEL_DTYPE, &dev).unwrap(),
        )];
        let mut cfg = sample_cfg();
        cfg.num_hidden_layers = 1;
        let err = validate_loaded_cache(&cache, &cfg, 8, MODEL_DTYPE)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("KV-head mismatch: expected 2 (4 attention heads), got 4"),
            "{err}"
        );

        let short_dim = vec![(
            Tensor::zeros((1, 2, 8, 4), MODEL_DTYPE, &dev).unwrap(),
            Tensor::zeros((1, 2, 8, 4), MODEL_DTYPE, &dev).unwrap(),
        )];
        let err = validate_loaded_cache(&short_dim, &cfg, 8, MODEL_DTYPE)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("head dim mismatch: expected 8, got 4"),
            "{err}"
        );
    }
}
