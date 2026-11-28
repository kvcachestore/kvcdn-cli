use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Tensor};

use crate::cli::BenchmarkArgs;
use crate::core::output::{atomic_write, resolve_output_path};
use crate::local::kv_io;
use crate::local::tokenize::{context_of_length, encode};
use crate::models::ModelConfig;
use crate::models::engine::{load_model, load_model_on, resolve_revision};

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
    let load = row.artifact_load_s.unwrap_or(0.0);
    let step = row.resident_step_s.unwrap_or(0.0);
    let e2e = row.speedup_e2e.unwrap_or(0.0);
    format!(
        "{base},{load:.5},{step:.5},{e2e:.2},{}",
        row.context_source.unwrap_or("unknown")
    )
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
) -> Result<(crate::models::KVCache, kv_io::KVArtifact, f64)> {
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
    let revision = resolve_revision(args.revision.as_deref());
    let mut bundle = if let Some(device) = args.device {
        load_model_on(&args.model, &revision, DType::F16, device)?
    } else {
        load_model(&args.model, &revision, DType::F16)?
    };

    let cfg = bundle.model.config().clone();
    let kv_heads = cfg.num_key_value_heads as f64;
    let head_dim = cfg.head_dim as f64;
    let bytes_per_tok = 2.0 * cfg.num_hidden_layers as f64 * kv_heads * head_dim * 2.0; // fp16

    let reps = args.reps.max(1);
    let artifact_mode = args.artifact.is_some();
    let mut rows: Vec<BenchmarkRow> = Vec::new();

    if let Some(path) = &args.artifact {
        if args.lengths.is_some() || args.context_file.is_some() {
            anyhow::bail!("--artifact cannot be combined with --lengths or --context-file");
        }

        let artifact_meta = kv_io::read_kv_metadata(path)?;
        if artifact_meta.quantized {
            anyhow::bail!("--artifact requires an unquantized KV artifact");
        }
        if artifact_meta.model_name != args.model {
            anyhow::bail!(
                "artifact model {} does not match --model {}",
                artifact_meta.model_name,
                args.model
            );
        }
        let len = artifact_meta.num_tokens;
        if len == 0 {
            anyhow::bail!("artifact contains zero tokens");
        }
        let (ctx_tokens, context_source) = match &artifact_meta.tokens {
            Some(tokens) if tokens.len() == len => (tokens.clone(), "artifact_tokens"),
            Some(tokens) => anyhow::bail!(
                "artifact has {} tokens but sidecar reports {len}",
                tokens.len()
            ),
            None => (context_of_length(&bundle.tokenizer, len)?, "synthetic"),
        };

        let prefill_s = time_full_prefill(&mut bundle, &ctx_tokens, reps)?;
        let kv_attn_s = time_kv_continuation(&mut bundle, &ctx_tokens, reps)?;
        let (cache, artifact, artifact_load_s) =
            time_artifact_load(Path::new(path), &mut bundle, reps)?;
        if artifact.artifact_kind != "artifact" {
            anyhow::bail!(
                "--artifact requires a base artifact, got artifact_kind {}",
                artifact.artifact_kind
            );
        }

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
        let context_text = if let Some(path) = &args.context_file {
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

    let output_path = resolve_output_path("benchmark", &args.model, &args.output, "csv")?;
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

    println!("device={:?}  model={}", bundle.device, args.model);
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
                r.artifact_load_s.unwrap_or(0.0),
                r.resident_step_s.unwrap_or(0.0),
                r.speedup_e2e.unwrap_or(0.0),
                r.context_source.unwrap_or("unknown")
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
}
