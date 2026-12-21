//! StreamingLLM-style windowed artifact variant: keep the first `sinks`
//! attention-sink tokens plus the last `tail` tokens of a long context, drop
//! the evicted middle. Pure tensor slicing over an existing artifact; no new
//! format, no retraining, and the sidecar records exactly which positions
//! survived so consumers can reason about the tradeoff.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::Tensor;

use crate::cli::WindowArgs;
use crate::core::output::ensure_kv_extension;
use crate::local::kv_io;
use crate::local::markers;
use crate::local::transform_write::{self, Tensors, TransformSpec};

/// Which token positions survive the window. Positions are absolute indices
/// into the artifact's token axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSpec {
    pub sinks: usize,
    pub tail: usize,
}

/// Select the surviving token indices for a cache of `num_tokens` tokens.
///
/// Returns the ascending list of kept positions: the first `sinks`, then the
/// last `tail`, de-duplicated and clamped to the artifact length. When the
/// window covers everything, the result is the full range.
pub fn window_indices(num_tokens: usize, spec: &WindowSpec) -> Vec<usize> {
    if spec.sinks == 0 && spec.tail == 0 {
        return (0..num_tokens).collect();
    }
    let sinks = spec.sinks.min(num_tokens);
    let tail = spec.tail.min(num_tokens.saturating_sub(sinks));
    let mut indices: Vec<usize> = (0..sinks).collect();
    indices.extend((num_tokens - tail)..num_tokens);
    indices
}

/// Slice a KV cache down to the given token positions along the token axis.
pub fn window_cache(
    cache: &[(Tensor, Tensor)],
    indices: &[usize],
) -> Result<Vec<(Tensor, Tensor)>> {
    let mut out = Vec::with_capacity(cache.len());
    for (layer, (k, v)) in cache.iter().enumerate() {
        let tokens = k.dim(2).context("KV tensor rank below 4")?;
        let mut k_sel = Vec::with_capacity(indices.len());
        let mut v_sel = Vec::with_capacity(indices.len());
        for &idx in indices {
            if idx >= tokens {
                anyhow::bail!(
                    "window index {idx} exceeds the token axis ({tokens}) at layer {layer}"
                );
            }
            k_sel.push(k.get_on_dim(2, idx)?);
            v_sel.push(v.get_on_dim(2, idx)?);
        }
        // Re-stack the selected slices back into rank-4 tensors.
        let k_stacked = Tensor::stack(&k_sel, 2)
            .with_context(|| format!("stacking key slices at layer {layer}"))?;
        let v_stacked = Tensor::stack(&v_sel, 2)
            .with_context(|| format!("stacking value slices at layer {layer}"))?;
        out.push((k_stacked, v_stacked));
    }
    Ok(out)
}

pub fn run(args: WindowArgs) -> Result<()> {
    let input = Path::new(&args.input);
    let (cache, source) = kv_io::load_kv(input, &candle_core::Device::Cpu)?;
    if source.quantized {
        anyhow::bail!(
            "kvcdn window does not support quantized artifacts; window a raw artifact instead"
        );
    }
    let num_tokens = cache
        .first()
        .context("cannot window an empty KV cache")?
        .0
        .dim(2)?;

    let spec = WindowSpec {
        sinks: args.sinks,
        tail: args.tail,
    };
    let indices = window_indices(num_tokens, &spec);
    if indices.len() == num_tokens {
        anyhow::bail!(
            "window ({} sinks + {} tail) covers all {num_tokens} tokens; nothing to evict",
            spec.sinks,
            spec.tail
        );
    }
    if indices.is_empty() {
        anyhow::bail!("window selected zero tokens");
    }

    let output = match &args.output {
        Some(p) => ensure_kv_extension(Path::new(p)),
        None => {
            let stem = Path::new(&args.input)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| args.input.clone());
            Path::new(&args.input)
                .with_file_name(format!("{stem}.w{}+{}.kv", spec.sinks, spec.tail))
        }
    };
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }

    let windowed = window_cache(&cache, &indices)?;
    let written = transform_write::write_transformed_files(
        TransformSpec {
            output: &output,
            inputs: &[input],
            model_name: &source.model_name,
            dtype: &source.dtype,
            storage_dtype: source.storage_dtype.as_deref(),
            quantized: false,
            num_tokens: indices.len(),
            prompt: source.prompt.clone(),
            tokens: source.tokens.as_ref().map(|tokens| {
                indices
                    .iter()
                    .filter_map(|&idx| tokens.get(idx).copied())
                    .collect::<Vec<u32>>()
            }),
            artifact_kind: "window".to_string(),
            base_digest: None,
        },
        Tensors::Raw(&windowed),
    )?;

    let (prompt_stored, scrubbed) =
        markers::from_artifact(&written, written.certificate.as_ref()).wire();
    println!(
        "windowed KV artifact: {} ({} -> {} tokens, {} sinks + {} tail, {:.1}% of source, prompt_stored={prompt_stored}, scrubbed={scrubbed})",
        output.display(),
        num_tokens,
        indices.len(),
        spec.sinks,
        spec.tail,
        written.nbytes as f64 / source.nbytes.max(1) as f64 * 100.0,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    fn cache(tokens: usize, layers: usize) -> Vec<(Tensor, Tensor)> {
        let dev = Device::Cpu;
        (0..layers)
            .map(|l| {
                let k = (Tensor::arange(0u32, (tokens * 4) as u32, &dev)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .reshape((1, 1, tokens, 4))
                    .unwrap()
                    + (l as f64 * 1000.0))
                    .unwrap();
                let v = k.clone();
                (k, v)
            })
            .collect()
    }

    #[test]
    fn window_indices_select_sinks_and_tail() {
        let spec = WindowSpec { sinks: 4, tail: 3 };
        assert_eq!(window_indices(10, &spec), vec![0, 1, 2, 3, 7, 8, 9]);
    }

    #[test]
    fn window_indices_clamp_to_artifact_length() {
        let spec = WindowSpec { sinks: 8, tail: 8 };
        assert_eq!(window_indices(5, &spec), vec![0, 1, 2, 3, 4]);
        let spec = WindowSpec { sinks: 0, tail: 0 };
        assert_eq!(window_indices(5, &spec), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn window_indices_deduplicate_overlap() {
        // sinks=6, tail=6 on 10 tokens: middle overlaps, no duplicates.
        let spec = WindowSpec { sinks: 6, tail: 6 };
        let idx = window_indices(10, &spec);
        let mut sorted = idx.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(idx, sorted);
        assert_eq!(idx, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn window_cache_slices_token_axis() -> Result<()> {
        let cache = cache(10, 2);
        let spec = WindowSpec { sinks: 2, tail: 3 };
        let idx = window_indices(10, &spec);
        let windowed = window_cache(&cache, &idx)?;
        assert_eq!(windowed.len(), 2);
        for (k, v) in &windowed {
            assert_eq!(k.dim(2)?, 5);
            assert_eq!(v.dim(2)?, 5);
        }
        // Spot-check values: position 0 and position 9 survive. The windowed
        // tensor holds 5 tokens, so source position 9 lands at index 4.
        let first = windowed[0]
            .0
            .get_on_dim(2, 0)?
            .flatten_all()?
            .to_vec1::<f32>()?[0];
        let last = windowed[0]
            .0
            .get_on_dim(2, 4)?
            .flatten_all()?
            .to_vec1::<f32>()?[0];
        assert_eq!(first, 0.0);
        assert_eq!(last, 9.0 * 4.0);
        Ok(())
    }

    #[test]
    fn window_cache_rejects_out_of_range_index() {
        let cache = cache(4, 1);
        let err = window_cache(&cache, &[0, 99]).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "unexpected: {err}");
    }

    #[test]
    fn run_writes_windowed_artifact_with_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("raw.kv");
        let output = dir.path().join("windowed.kv");
        let tokens = vec![10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        kv_io::save_kv_with_meta(
            &cache(10, 2),
            &input,
            "test-model",
            Some("p".into()),
            Some(tokens),
        )?;

        let args = WindowArgs {
            input: input.to_string_lossy().to_string(),
            output: Some(output.to_string_lossy().to_string()),
            sinks: 2,
            tail: 3,
        };
        run(args)?;

        let (loaded, artifact) = kv_io::load_kv(&output, &candle_core::Device::Cpu)?;
        assert_eq!(artifact.num_tokens, 5);
        assert_eq!(artifact.artifact_kind, "window");
        assert_eq!(artifact.tokens, Some(vec![10, 11, 17, 18, 19]));
        assert_eq!(loaded[0].0.dim(2)?, 5);
        Ok(())
    }

    #[test]
    fn run_refuses_full_coverage_window() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("raw.kv");
        kv_io::save_kv_with_meta(&cache(4, 1), &input, "test-model", None, None)?;
        let args = WindowArgs {
            input: input.to_string_lossy().to_string(),
            output: Some(dir.path().join("out.kv").to_string_lossy().to_string()),
            sinks: 2,
            tail: 2,
        };
        let err = run(args).unwrap_err();
        assert!(err.to_string().contains("covers all"), "unexpected: {err}");
        Ok(())
    }

    #[test]
    fn run_refuses_quantized_input() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("q.kv");
        let quantized = crate::local::kv_quant::quantize_kv(&cache(8, 1))?;
        kv_io::save_quantized_kv(&quantized, &input, "test-model", kv_io::QuantDtype::Int8)?;
        let args = WindowArgs {
            input: input.to_string_lossy().to_string(),
            output: Some(dir.path().join("out.kv").to_string_lossy().to_string()),
            sinks: 2,
            tail: 2,
        };
        let err = run(args).unwrap_err();
        assert!(err.to_string().contains("quantized"), "unexpected: {err}");
        Ok(())
    }
}
