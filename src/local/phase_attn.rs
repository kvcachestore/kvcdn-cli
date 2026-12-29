//! Two-stage Phase Attention: prefill observation-score KV eviction into a
//! compactly re-positioned `.kv` artifact, plus query-aware sparse decode at
//! continuation time. Lossy by design: reports token match rate against full-KV
//! continuation without issuing a token-exact certificate.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use candle_core::{DType, Tensor};

use crate::cli::PhaseAttnArgs;
use crate::core::common::pick_device;
use crate::core::output::ensure_kv_extension;
use crate::local::continuation::generate;
use crate::local::kv_io;
use crate::local::markers;
use crate::local::prefill::prefill;
use crate::local::tokenize::{encode, encode_for_cache};
use crate::local::transform_write::{self, Tensors, TransformSpec};
use crate::models::engine::{load_model_on, resolve_revision};
use crate::models::phase::{PhaseSelectParams, select_layer_indices};
use crate::models::{
    KVCache, PHASE_ARTIFACT_KIND, PHASE_META_VERSION, PhaseAttentionMeta, RotaryEmbedding,
    SparseDecodeConfig,
};

/// Validate CLI parameters that do not require model weights.
pub(crate) fn validate_phase_args(args: &PhaseAttnArgs) -> Result<()> {
    if args.budget == 0 {
        anyhow::bail!("--budget must be positive");
    }
    if args.obs_window == 0 {
        anyhow::bail!("--obs-window must be positive");
    }
    if args.pool_kernel == 0 {
        anyhow::bail!("--pool-kernel must be positive (use 1 to disable pooling)");
    }
    if args.page_size == 0 {
        anyhow::bail!("--page-size must be positive");
    }
    if !args.head_dim_ratio.is_finite() || args.head_dim_ratio <= 0.0 || args.head_dim_ratio > 1.0 {
        anyhow::bail!(
            "--head-dim-ratio must be in (0, 1], got {}",
            args.head_dim_ratio
        );
    }
    if args.format != "text" && args.format != "json" {
        anyhow::bail!("--format must be text or json, got {:?}", args.format);
    }
    Ok(())
}

/// Slice V at surviving positions and strip/re-apply K RoPE from original to dense positions.
pub(crate) fn build_compacted_cache(
    full_cache: &KVCache,
    positions_per_layer: &[Vec<usize>],
    rotary: &RotaryEmbedding,
) -> Result<KVCache> {
    if full_cache.is_empty() || full_cache.len() != positions_per_layer.len() {
        anyhow::bail!(
            "cache layer count ({}) and position layer count ({}) must be non-empty and equal",
            full_cache.len(),
            positions_per_layer.len()
        );
    }
    let expected_m = positions_per_layer[0].len();
    if expected_m == 0 {
        anyhow::bail!("phase selection produced zero surviving positions");
    }

    let mut out = Vec::with_capacity(full_cache.len());
    for (layer, ((k, v), positions)) in full_cache
        .iter()
        .zip(positions_per_layer.iter())
        .enumerate()
    {
        if positions.len() != expected_m {
            anyhow::bail!(
                "layer {layer} has {} surviving positions, expected {expected_m}",
                positions.len()
            );
        }
        let seq_len = k.dim(2).context("K tensor rank below 4")?;
        if v.dim(2)? != seq_len {
            anyhow::bail!("K and V sequence lengths differ at layer {layer}");
        }
        if positions.iter().any(|&idx| idx >= seq_len) {
            anyhow::bail!("surviving position exceeds cache length {seq_len} at layer {layer}");
        }

        let mut k_parts = Vec::with_capacity(positions.len());
        let mut v_parts = Vec::with_capacity(positions.len());
        for &idx in positions {
            k_parts.push(k.get_on_dim(2, idx)?.contiguous()?);
            v_parts.push(v.get_on_dim(2, idx)?.contiguous()?);
        }
        let k_refs: Vec<&Tensor> = k_parts.iter().collect();
        let v_refs: Vec<&Tensor> = v_parts.iter().collect();
        let k_sel = Tensor::stack(&k_refs, 2)?;
        let v_sel = Tensor::stack(&v_refs, 2)?;
        let orig_u32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        let k_repositioned = rotary.reposition_keys(&k_sel, &orig_u32)?;
        out.push((k_repositioned, v_sel));
    }
    Ok(out)
}

fn resolve_output(args: &PhaseAttnArgs) -> PathBuf {
    if let Some(p) = &args.output {
        return ensure_kv_extension(Path::new(p));
    }
    if let Some(ctx_path) = &args.context_source.context_file {
        let in_path = Path::new(ctx_path);
        let stem = in_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "context".to_string());
        return in_path.with_file_name(format!("{stem}.phase.kv"));
    }
    ensure_kv_extension(Path::new("phase-attn"))
}

pub fn run(args: PhaseAttnArgs) -> Result<()> {
    validate_phase_args(&args)?;
    let device = args
        .device
        .clone()
        .unwrap_or_else(|| pick_device().unwrap_or(candle_core::Device::Cpu));
    let mut bundle = load_model_on(
        &args.model_selection.model,
        &resolve_revision(args.model_selection.revision.as_deref()),
        DType::F16,
        device,
    )?;
    if !bundle.model.supports_phase_attention() {
        anyhow::bail!(
            "kvcdn phase-attn does not support model family {}; supported families: Llama, Qwen2, Qwen3",
            args.model_selection.model
        );
    }
    let rope_cfg = bundle
        .model
        .rope_config()
        .context("phase-attn requires a model with RoPE configuration")?;
    let model_cfg = bundle.model.config();
    let num_kv_heads = model_cfg.num_key_value_heads;
    let head_dim = model_cfg.head_dim;

    let context = if let Some(path) = &args.context_source.context_file {
        fs::read_to_string(path).with_context(|| format!("reading context file {path:?}"))?
    } else {
        ("Retrieval-augmented generation reuses documents across many ".to_string()
            + "queries. Prefilling the same long document repeatedly wastes "
            + "compute. ")
            .repeat(20)
    };
    let ctx_tokens = encode_for_cache(&bundle.tokenizer, &context)?;
    let q_tokens = encode(&bundle.tokenizer, &args.context_source.question, false)?;
    let total_tokens = ctx_tokens.len();
    if total_tokens <= args.obs_window {
        anyhow::bail!(
            "context has {total_tokens} tokens, which must exceed --obs-window ({})",
            args.obs_window
        );
    }
    if args.budget >= total_tokens {
        anyhow::bail!(
            "--budget ({}) covers all {total_tokens} context tokens; nothing to evict",
            args.budget
        );
    }

    let sparse_cfg = SparseDecodeConfig {
        top_k: args.decode_top_k.unwrap_or(args.budget / 2),
        recent_tail: args.recent_tail,
        page_size: args.page_size,
        head_dim_top_k: ((head_dim as f32 * args.head_dim_ratio).round() as usize)
            .clamp(1, head_dim),
    };

    // Prefill context once with observation scoring, then run both continuations from it.
    bundle.model.clear_kv_cache();
    bundle.model.set_prefill_score_window(args.obs_window)?;
    let prefilled = prefill(&mut bundle, &ctx_tokens)?;
    let full_cache = prefilled;
    let scores = bundle
        .model
        .take_prefill_kv_scores()?
        .context("model did not return prefill attention scores")?;
    bundle.model.set_prefill_score_window(0)?;
    bundle.model.set_sparse_decode(None)?;
    if scores.per_layer.len() != full_cache.len() {
        anyhow::bail!("captured score layer count does not match cache layer count");
    }

    bundle.model.set_kv_cache(full_cache.clone())?;
    let baseline_tokens = generate(&mut bundle, &q_tokens, total_tokens, args.n)?;

    let select_params = PhaseSelectParams {
        budget: args.budget,
        obs_window: args.obs_window,
        sinks: args.sinks,
        pool_kernel: args.pool_kernel,
    };
    let mut positions_per_layer = Vec::with_capacity(scores.per_layer.len());
    for layer_scores in &scores.per_layer {
        positions_per_layer.push(select_layer_indices(
            layer_scores,
            num_kv_heads,
            scores.prefix_len,
            total_tokens,
            &select_params,
        )?);
    }

    let rotary = RotaryEmbedding::from_config(
        &rope_cfg,
        total_tokens.max(1),
        bundle.model.kv_dtype(),
        &bundle.device,
    )?;
    let comp_cache = build_compacted_cache(&full_cache, &positions_per_layer, &rotary)?;
    let kept_tokens = comp_cache[0].0.dim(2)?;
    let dtype = format!("{:?}", comp_cache[0].0.dtype());
    let full_bytes: usize = full_cache
        .iter()
        .map(|(k, v)| (k.elem_count() + v.elem_count()) * k.dtype().size_in_bytes())
        .sum();

    let output = resolve_output(&args);
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let surviving_layer0_tokens: Vec<u32> = positions_per_layer[0]
        .iter()
        .map(|&pos| ctx_tokens[pos])
        .collect();
    let written = transform_write::write_transformed_files(
        TransformSpec {
            output: &output,
            inputs: &[],
            model_name: &args.model_selection.model,
            dtype: &dtype,
            storage_dtype: Some(&dtype),
            quantized: false,
            num_tokens: kept_tokens,
            prompt: Some(context.clone()),
            tokens: Some(surviving_layer0_tokens),
            artifact_kind: PHASE_ARTIFACT_KIND.to_string(),
            base_digest: None,
        },
        Tensors::Raw(&comp_cache),
    )?;

    let meta = PhaseAttentionMeta {
        version: PHASE_META_VERSION,
        original_num_tokens: total_tokens,
        budget: args.budget,
        obs_window: args.obs_window,
        sinks: args.sinks,
        pool_kernel: args.pool_kernel,
        positions_per_layer,
        sparse_decode: sparse_cfg.clone(),
    };
    let mut sidecar =
        kv_io::read_meta(&output)?.context("phase-attn sidecar missing immediately after write")?;
    sidecar.phase = Some(meta);
    kv_io::write_meta(&output, &sidecar)?;

    bundle.model.set_kv_cache(comp_cache)?;
    bundle.model.set_sparse_decode(Some(sparse_cfg))?;
    let phase_tokens = generate(&mut bundle, &q_tokens, kept_tokens, args.n)?;

    let matched = baseline_tokens
        .iter()
        .zip(&phase_tokens)
        .filter(|(a, b)| a == b)
        .count();
    let baseline_text = bundle
        .tokenizer
        .decode(&baseline_tokens, false)
        .map_err(|e| anyhow::anyhow!(e))?;
    let phase_text = bundle
        .tokenizer
        .decode(&phase_tokens, false)
        .map_err(|e| anyhow::anyhow!(e))?;
    let (prompt_stored, scrubbed) =
        markers::from_artifact(&sidecar, sidecar.certificate.as_ref()).wire();

    if args.format == "json" {
        let value = serde_json::json!({
            "model": args.model_selection.model,
            "path": output.display().to_string(),
            "original_tokens": total_tokens,
            "kept_tokens": kept_tokens,
            "retention": kept_tokens as f64 / total_tokens.max(1) as f64,
            "full_bytes": full_bytes,
            "artifact_bytes": written.nbytes,
            "matched_tokens": matched,
            "compared_tokens": args.n,
            "baseline_tokens": baseline_tokens,
            "phase_tokens": phase_tokens,
            "baseline_text": baseline_text,
            "phase_text": phase_text,
            "prompt_stored": prompt_stored,
            "scrubbed": scrubbed,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!(
            "device={:?}  model={}",
            bundle.device, args.model_selection.model
        );
        println!(
            "phase-attn artifact: {} ({} -> {} tokens, {:.1}% retained, {:.1}% of full KV tensor bytes, prompt_stored={prompt_stored}, scrubbed={scrubbed})",
            output.display(),
            total_tokens,
            kept_tokens,
            kept_tokens as f64 / total_tokens.max(1) as f64 * 100.0,
            written.nbytes as f64 / full_bytes.max(1) as f64 * 100.0,
        );
        println!(
            "greedy continuation match vs full KV: {matched}/{} ({:.1}%)",
            args.n,
            matched as f64 / args.n.max(1) as f64 * 100.0
        );
        println!("full KV continuation: {baseline_text:?}");
        println!("phase-attn continuation: {phase_text:?}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use clap::Parser;

    #[test]
    fn phase_args_defaults_and_custom_parse() {
        let args = PhaseAttnArgs::try_parse_from(["phase-attn", "--context-file", "ctx.txt"])
            .expect("parse defaults");
        assert_eq!(args.budget, 1024);
        assert_eq!(args.obs_window, 32);
        assert_eq!(args.sinks, 4);
        assert_eq!(args.pool_kernel, 7);
        assert_eq!(args.decode_top_k, None);
        assert_eq!(args.recent_tail, 64);
        assert_eq!(args.page_size, 16);
        assert_eq!(args.head_dim_ratio, 0.25);
        assert_eq!(args.n, 32);
        assert_eq!(args.format, "text");
        validate_phase_args(&args).expect("defaults are valid");

        for bad in [
            vec!["--budget", "0"],
            vec!["--obs-window", "0"],
            vec!["--pool-kernel", "0"],
            vec!["--page-size", "0"],
            vec!["--head-dim-ratio", "0"],
            vec!["--head-dim-ratio", "1.5"],
            vec!["--format", "yaml"],
        ] {
            let mut argv = vec!["phase-attn"];
            argv.extend(bad);
            let parsed = PhaseAttnArgs::try_parse_from(argv).expect("clap parses flags");
            assert!(
                validate_phase_args(&parsed).is_err(),
                "expected invalid args for {parsed:?}"
            );
        }
    }

    #[test]
    fn adapters_capture_scores_and_run_sparse_decode_end_to_end() {
        use crate::models::CausalLM;
        use candle_nn::{VarBuilder, VarMap};

        type ModelFactory = Box<dyn Fn() -> candle_core::Result<Box<dyn CausalLM>>>;
        let mut builders: Vec<(String, ModelFactory)> = Vec::new();

        {
            let json = serde_json::json!({
                "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "max_position_embeddings": 256, "sliding_window": 0, "max_window_layers": 2,
                "tie_word_embeddings": true, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
                "use_sliding_window": false, "hidden_act": "silu"
            });
            builders.push((
                "qwen2".to_string(),
                Box::new(move || {
                    let (vm, dev) = (VarMap::new(), Device::Cpu);
                    let cfg: crate::models::qwen2::Config =
                        serde_json::from_value(json.clone()).unwrap();
                    let m = crate::models::qwen2::ModelForCausalLM::new(
                        &cfg,
                        VarBuilder::from_varmap(&vm, DType::F32, &dev),
                    )?;
                    Ok(Box::new(m))
                }),
            ));
        }
        {
            let json = serde_json::json!({
                "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "head_dim": 8,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "max_position_embeddings": 256, "sliding_window": null, "max_window_layers": 2,
                "attention_bias": false, "tie_word_embeddings": true, "rope_theta": 10000.0,
                "rms_norm_eps": 1e-6, "use_sliding_window": false, "hidden_act": "silu"
            });
            builders.push((
                "qwen3".to_string(),
                Box::new(move || {
                    let (vm, dev) = (VarMap::new(), Device::Cpu);
                    let cfg: crate::models::qwen3::Config =
                        serde_json::from_value(json.clone()).unwrap();
                    let m = crate::models::qwen3::ModelForCausalLM::new(
                        &cfg,
                        VarBuilder::from_varmap(&vm, DType::F32, &dev),
                    )?;
                    Ok(Box::new(m))
                }),
            ));
        }
        {
            let json = serde_json::json!({
                "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6, "max_position_embeddings": 256,
                "tie_word_embeddings": true, "bos_token_id": 1, "eos_token_id": 2
            });
            builders.push((
                "llama".to_string(),
                Box::new(move || {
                    let (vm, dev) = (VarMap::new(), Device::Cpu);
                    let cfg: crate::models::llama::Config =
                        serde_json::from_value(json.clone()).unwrap();
                    let m = crate::models::llama::ModelForCausalLM::new(
                        &cfg,
                        VarBuilder::from_varmap(&vm, DType::F32, &dev),
                        &dev,
                    )?;
                    Ok(Box::new(m))
                }),
            ));
        }

        for (name, make_model) in builders {
            let mut model = make_model().unwrap_or_else(|e| panic!("{name} build failed: {e}"));
            assert!(
                model.supports_phase_attention(),
                "{name} should support phase"
            );
            model.set_prefill_score_window(4).unwrap();
            let ids =
                Tensor::from_vec((10u32..34).collect::<Vec<_>>(), (1, 24), &Device::Cpu).unwrap();
            model.clear_kv_cache();
            model
                .forward(&ids, 0)
                .unwrap_or_else(|e| panic!("{name} prefill failed: {e}"));
            let full_cache = model.get_kv_cache().unwrap();
            let scores = model
                .take_prefill_kv_scores()
                .unwrap()
                .expect("scores captured");
            assert_eq!(model.take_prefill_kv_scores().unwrap(), None);
            assert_eq!(scores.prefix_len, 20, "{name}");
            assert_eq!(scores.per_layer.len(), 2, "{name}");
            for flat in &scores.per_layer {
                assert_eq!(flat.len(), 2 * 20, "{name}");
                assert!(
                    flat.iter().all(|&v| v > 0.0),
                    "{name} expected positive scores"
                );
            }
            model.set_prefill_score_window(0).unwrap();

            let params = PhaseSelectParams {
                budget: 10,
                obs_window: 4,
                sinks: 1,
                pool_kernel: 3,
            };
            let positions: Vec<Vec<usize>> = scores
                .per_layer
                .iter()
                .map(|s| select_layer_indices(s, 2, scores.prefix_len, 24, &params).unwrap())
                .collect();
            let rope_cfg = model.rope_config().unwrap();
            let rotary =
                RotaryEmbedding::from_config(&rope_cfg, 64, model.kv_dtype(), &Device::Cpu)
                    .unwrap();
            let comp = build_compacted_cache(&full_cache, &positions, &rotary).unwrap();
            let kept = comp[0].0.dim(2).unwrap();
            assert!((5..=10).contains(&kept), "{name} kept={kept}");

            model.set_kv_cache(comp).unwrap();
            model
                .set_sparse_decode(Some(SparseDecodeConfig {
                    top_k: 4,
                    recent_tail: 3,
                    page_size: 2,
                    head_dim_top_k: 4,
                }))
                .unwrap();

            // Multi-token continuation prompt uses dense fallback with existing mask width.
            let q_in = Tensor::from_vec(vec![40u32, 41, 42], (1, 3), &Device::Cpu).unwrap();
            let logits = model
                .forward(&q_in, kept)
                .unwrap_or_else(|e| panic!("{name} prompt forward failed: {e}"));
            let flat_l = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(
                flat_l.iter().all(|v| v.is_finite()),
                "{name} non-finite prompt logits"
            );

            for step in 0..6usize {
                let next_tok = (45 + step) as u32;
                let tok_t = Tensor::from_vec(vec![next_tok], (1, 1), &Device::Cpu).unwrap();
                let logits = model
                    .forward(&tok_t, kept + 3 + step)
                    .unwrap_or_else(|e| panic!("{name} sparse step {step} failed: {e}"));
                let vals = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert!(
                    vals.iter().all(|v| v.is_finite()),
                    "{name} non-finite step logits"
                );
                let cache_len = model.get_kv_cache().unwrap()[0].0.dim(2).unwrap();
                assert_eq!(
                    cache_len,
                    kept + 3 + step + 1,
                    "{name} resident cache length"
                );
            }
        }
    }

    #[test]
    fn build_compacted_cache_slices_values_and_repositions_keys() {
        use crate::models::Rope;
        let dev = Device::Cpu;
        let rope = RotaryEmbedding::new(4, 32, 10_000.0, None, DType::F32, &dev).unwrap();
        let k = Tensor::from_vec(
            (0..48).map(|v| v as f32).collect::<Vec<_>>(),
            (1, 2, 6, 4),
            &dev,
        )
        .unwrap();
        let v = Tensor::from_vec(
            (100..148).map(|val| val as f32).collect::<Vec<_>>(),
            (1, 2, 6, 4),
            &dev,
        )
        .unwrap();
        let k_rot_orig = rope.apply(&k, 0).unwrap();
        let full = vec![(k_rot_orig, v.clone())];
        let positions = vec![vec![0, 2, 5]];
        let got = build_compacted_cache(&full, &positions, &rope).expect("compact cache");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0.dims4().unwrap(), (1, 2, 3, 4));
        assert_eq!(got[0].1.dims4().unwrap(), (1, 2, 3, 4));

        let v_got = got[0].1.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let v_orig = v.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for head in 0..2 {
            for (new_pos, &old_pos) in [0usize, 2, 5].iter().enumerate() {
                for d in 0..4 {
                    assert_eq!(
                        v_got[(head * 3 + new_pos) * 4 + d],
                        v_orig[(head * 6 + old_pos) * 4 + d]
                    );
                }
            }
        }

        let mut unrot_parts = Vec::new();
        for &old_pos in &[0usize, 2, 5] {
            unrot_parts.push(k.get_on_dim(2, old_pos).unwrap().contiguous().unwrap());
        }
        let refs: Vec<&Tensor> = unrot_parts.iter().collect();
        let k_dense_unrot = Tensor::stack(&refs, 2).unwrap();
        let expected_k = rope.apply(&k_dense_unrot, 0).unwrap();
        let k_got = got[0].0.clone();
        let max_diff = (expected_k - k_got)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max_diff < 1e-3, "repositioned key mismatch: {max_diff}");
    }
}
