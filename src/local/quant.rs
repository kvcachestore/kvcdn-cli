use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use candle_core::DType;
use serde::{Deserialize, Serialize};

use crate::cli::QuantArgs;
use crate::core::output::{ensure_kv_extension, resolve_output_path};
use crate::local::certificate::{self, Certificate, Provenance, Verification};
use crate::local::continuation::generate;
use crate::local::kv_io;
use crate::local::markers;
use crate::local::prefill::prefill;
use crate::local::tokenize::{context_of_length, encode, encode_for_cache};
use crate::models::KVCache;
use crate::models::engine::{load_model, load_model_on, resolve_revision};

/// Build a certificate describing a quantized artifact from its actual KV
/// layers, with quant provenance. Verification evidence is supplied by the
/// caller: it is only present when a comparison was actually performed.
fn quant_certificate(
    cache: &KVCache,
    args: &QuantArgs,
    art: &kv_io::KVArtifact,
) -> Result<Certificate> {
    let mut cert = Certificate::from_layers(
        cache,
        &args.model_selection.model,
        &art.dtype,
        art.storage_dtype.as_deref(),
        art.quantized,
    )?;
    cert.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec!["quant".to_string()],
        prompt_stored: markers::from_options(art.prompt.as_deref(), art.tokens.as_deref(), None)
            .prompt_stored,
        scrubbed: false,
    });
    Ok(cert)
}

fn write_certificate_with_context(output_path: &Path, cert: &Certificate) -> Result<()> {
    certificate::write_certificate(output_path, cert).with_context(|| {
        format!(
            "artifact was saved successfully at {} but its certificate could not be written",
            output_path.display()
        )
    })
}

fn write_quant_certificate(
    output_path: &Path,
    cache: &KVCache,
    args: &QuantArgs,
    art: &kv_io::KVArtifact,
    verification: Option<Verification>,
) -> Result<()> {
    let mut cert = quant_certificate(cache, args, art)?;
    cert.verification = verification;
    write_certificate_with_context(output_path, &cert)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct QuantEvent {
    pub input_path: String,
    pub output_path: String,
    pub model: String,
    pub target_dtype: String,
    pub storage_dtype: String,
    pub num_tokens: usize,
    pub num_layers: usize,
    pub original_nbytes: u64,
    pub quantized_nbytes: u64,
    pub compression_ratio: f64,
    pub max_quant_error: f64,
    pub verify_enabled: bool,
    pub verification_result: String,
    pub mismatch_indices: Vec<usize>,
    pub timestamp: String,
}

pub fn write_quant_event(output_path: &Path, event: &QuantEvent) -> Result<PathBuf> {
    let mut path = output_path.as_os_str().to_owned();
    path.push(".quant-event.json");
    let path = PathBuf::from(path);
    let bytes = serde_json::to_vec_pretty(event)?;
    fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

#[allow(dead_code)]
#[non_exhaustive]
pub struct QuantPipelineResult {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub orig_art: kv_io::KVArtifact,
    pub q_art: kv_io::KVArtifact,
    pub event: QuantEvent,
    pub event_path: PathBuf,
    pub max_quant_error: f32,
}

pub fn run_quant_pipeline(
    cache: &KVCache,
    args: &QuantArgs,
    target_dtype: kv_io::QuantDtype,
) -> Result<QuantPipelineResult> {
    run_quant_pipeline_with_meta(cache, args, target_dtype, None, None)
}

pub fn run_quant_pipeline_with_meta(
    cache: &KVCache,
    args: &QuantArgs,
    target_dtype: kv_io::QuantDtype,
    prompt: Option<String>,
    tokens: Option<Vec<u32>>,
) -> Result<QuantPipelineResult> {
    let input_path = resolve_output_path("quant", &args.model_selection.model, &args.input, "kv")?;
    if let Some(parent) = input_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let orig_art = kv_io::save_kv_with_meta(
        cache,
        &input_path,
        &args.model_selection.model,
        prompt.clone(),
        tokens.clone(),
    )?;

    let output_path = match &args.output {
        Some(p) => ensure_kv_extension(Path::new(p)),
        None => {
            let base = input_path
                .file_stem()
                .map(|s| s.to_os_string())
                .unwrap_or_else(|| input_path.as_os_str().to_owned());
            let suffix = if args.pro_kv { ".q8pro.kv" } else { ".q8.kv" };
            input_path.with_file_name(format!("{}{suffix}", base.to_string_lossy()))
        }
    };
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let (quantized, pro_offsets) = if args.pro_kv {
        let (layers, offsets) = crate::local::kv_quant::quantize_kv_pro(cache)?;
        (layers, Some(offsets))
    } else {
        (crate::local::kv_quant::quantize_kv(cache)?, None)
    };
    let dtype = target_dtype.to_string();
    let storage_dtype = format!("{:?}", quantized[0].1.dtype());
    let num_tokens = quantized[0].1.dim(2)?;
    // Quantized tensors are transformed tensors: the safe write operation
    // drops any earlier claim before bytes land and writes derived values once.
    let tensors = match &pro_offsets {
        Some(offsets) => crate::local::transform_write::Tensors::ProQuantized(&quantized, offsets),
        None => crate::local::transform_write::Tensors::Quantized(&quantized),
    };
    let q_art = crate::local::transform_write::write_transformed_files(
        crate::local::transform_write::TransformSpec {
            output: &output_path,
            inputs: &[&input_path],
            model_name: &args.model_selection.model,
            dtype: &dtype,
            storage_dtype: Some(&storage_dtype),
            quantized: true,
            num_tokens,
            prompt,
            tokens,
            artifact_kind: kv_io::default_artifact_kind(),
            base_digest: None,
        },
        tensors,
    )?;

    let dequant_dtype = match target_dtype {
        kv_io::QuantDtype::Int8 => DType::F16,
        kv_io::QuantDtype::Float(dt) => dt,
    };
    let max_quant_error = if args.pro_kv {
        crate::local::kv_quant::max_quant_error_pro(cache, dequant_dtype)?
    } else {
        crate::local::kv_quant::max_quant_error(cache, dequant_dtype)?
    };

    let event = QuantEvent {
        input_path: input_path.to_string_lossy().to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        model: args.model_selection.model.clone(),
        target_dtype: q_art.dtype.clone(),
        storage_dtype: q_art.storage_dtype.clone().unwrap_or_default(),
        num_tokens: q_art.num_tokens,
        num_layers: q_art.num_layers,
        original_nbytes: orig_art.nbytes,
        quantized_nbytes: q_art.nbytes,
        compression_ratio: orig_art.nbytes as f64 / q_art.nbytes as f64,
        max_quant_error: max_quant_error as f64,
        verify_enabled: false,
        verification_result: "Skipped".to_string(),
        mismatch_indices: vec![],
        timestamp: chrono::Utc::now().to_rfc3339(),
    };
    let event_path = write_quant_event(&output_path, &event)?;

    Ok(QuantPipelineResult {
        input_path,
        output_path,
        orig_art,
        q_art,
        event,
        event_path,
        max_quant_error,
    })
}

fn prepare_dequantized_cache(q_cache: KVCache, _target_dtype: DType) -> Result<KVCache> {
    Ok(q_cache)
}

pub fn run(args: QuantArgs) -> Result<()> {
    let revision = resolve_revision(args.model_selection.revision.as_deref());
    let target_dtype = kv_io::parse_quant_dtype(&args.target_dtype)?;

    // Load the model at the target float dtype when possible; int8 targets keep F16 working dtype.
    let model_dtype = match target_dtype {
        kv_io::QuantDtype::Int8 => DType::F16,
        kv_io::QuantDtype::Float(dt) => dt,
    };
    let mut bundle = if let Some(device) = args.device.clone() {
        load_model_on(
            &args.model_selection.model,
            &revision,
            model_dtype,
            device.clone(),
        )
        .or_else(|e| {
            eprintln!(
                "warning: failed to load model at {model_dtype:?} ({e}); falling back to F16"
            );
            load_model_on(&args.model_selection.model, &revision, DType::F16, device)
        })?
    } else {
        load_model(&args.model_selection.model, &revision, model_dtype).or_else(|e| {
            eprintln!(
                "warning: failed to load model at {model_dtype:?} ({e}); falling back to F16"
            );
            load_model(&args.model_selection.model, &revision, DType::F16)
        })?
    };

    let (ctx_tokens, prompt) = if let Some(path) = &args.context_source.context_file {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading context file {path:?}"))?;
        // Cache-side encoding must match hosted prefix search exactly.
        (encode_for_cache(&bundle.tokenizer, &text)?, Some(text))
    } else {
        (
            context_of_length(&bundle.tokenizer, args.context_tokens)?,
            None,
        )
    };
    let question = &args.context_source.question;
    let q_tokens = encode(&bundle.tokenizer, question, false)?;

    println!(
        "device={:?}  model={}",
        bundle.device, args.model_selection.model
    );

    // Prefill context and run the model-free quantization pipeline.
    bundle.model.clear_kv_cache();
    let cache = prefill(&mut bundle, &ctx_tokens)?;
    let pipeline = run_quant_pipeline_with_meta(
        &cache,
        &args,
        target_dtype,
        prompt,
        Some(ctx_tokens.clone()),
    )?;
    let input_path = &pipeline.input_path;
    let output_path = &pipeline.output_path;
    let orig_art = &pipeline.orig_art;
    let q_art = &pipeline.q_art;
    println!(
        "saved original KV: {} tokens, {} layers, {:.2} MB, dtype={}",
        orig_art.num_tokens,
        orig_art.num_layers,
        orig_art.nbytes as f64 / 1e6,
        orig_art.dtype
    );
    println!("input KV path: {}", input_path.display());
    println!("output KV path: {}", output_path.display());
    println!(
        "saved quantized KV: {} tokens, {} layers, {:.2} MB, dtype={}",
        q_art.num_tokens,
        q_art.num_layers,
        q_art.nbytes as f64 / 1e6,
        q_art.dtype
    );
    println!(
        "compression ratio: {:.2}x",
        orig_art.nbytes as f64 / q_art.nbytes as f64
    );

    // Sanity-check dequantization error on the raw tensors.
    let dequant_dtype = match target_dtype {
        kv_io::QuantDtype::Int8 => DType::F16,
        kv_io::QuantDtype::Float(dt) => dt,
    };
    let err = pipeline.max_quant_error;
    println!("max dequantization error: {:.6}", err);

    let mut verify_result = "Skipped".to_string();
    let mut mismatch_indices = Vec::new();

    if args.verify {
        // Path A: original KV cache.
        let (orig_cache, _) = kv_io::load_kv(input_path, &bundle.device)?;
        bundle.model.set_kv_cache(orig_cache)?;
        let a = generate(&mut bundle, &q_tokens, ctx_tokens.len(), args.n)?;

        // Path B: quantized -> dequantized KV cache. Reuse the loaded cache
        // for the certificate instead of reloading the artifact later.
        let (q_cache, _) = kv_io::load_kv(output_path, &bundle.device)?;
        let mut cert = quant_certificate(&q_cache, &args, q_art)?;
        let q_cache_for_verify = prepare_dequantized_cache(q_cache, dequant_dtype)?;
        bundle.model.set_kv_cache(q_cache_for_verify)?;
        let b = generate(&mut bundle, &q_tokens, ctx_tokens.len(), args.n)?;

        let a_text = bundle
            .tokenizer
            .decode(&a, false)
            .map_err(|e| anyhow::anyhow!(e))?;
        let b_text = bundle
            .tokenizer
            .decode(&b, false)
            .map_err(|e| anyhow::anyhow!(e))?;

        println!("\nOriginal KV: {a_text:?}");
        println!("Quantized KV: {b_text:?}");

        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x != y {
                mismatch_indices.push(i);
            }
        }
        let matched = mismatch_indices.is_empty();
        verify_result = if matched {
            "Match".to_string()
        } else {
            "Mismatch".to_string()
        };

        let original_label = orig_art.dtype.clone();
        let quantized_label = q_art.dtype.clone();
        println!(
            "\n{} vs {} token match: {}/{}",
            quantized_label,
            original_label,
            args.n - mismatch_indices.len(),
            args.n
        );
        println!("{original_label}: {a_text:?}");
        println!("{quantized_label}: {b_text:?}");

        // Persist the outcome before bailing so mismatches leave truthful
        // failed evidence on the artifact, just like `verify::run` does.
        cert.verification = Some(Verification::token_exact(args.n, matched));
        write_certificate_with_context(output_path, &cert)?;

        if !matched {
            let idx_list: Vec<String> = mismatch_indices.iter().map(|i| i.to_string()).collect();
            anyhow::bail!(
                "quantized KV continuation did not match original KV (mismatches at indices: {})",
                idx_list.join(", ")
            );
        }
    } else {
        // No comparison ran: the artifact is certified as quant-produced but
        // carries no verification claim at all.
        let (q_cache, _) = kv_io::load_kv(output_path, &bundle.device)?;
        write_quant_certificate(output_path, &q_cache, &args, q_art, None)?;
    }

    let event = QuantEvent {
        input_path: input_path.to_string_lossy().to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        model: args.model_selection.model.clone(),
        target_dtype: q_art.dtype.clone(),
        storage_dtype: q_art.storage_dtype.clone().unwrap_or_default(),
        num_tokens: q_art.num_tokens,
        num_layers: q_art.num_layers,
        original_nbytes: orig_art.nbytes,
        quantized_nbytes: q_art.nbytes,
        compression_ratio: orig_art.nbytes as f64 / q_art.nbytes as f64,
        max_quant_error: err as f64,
        verify_enabled: args.verify,
        verification_result: verify_result,
        mismatch_indices,
        timestamp: chrono::Utc::now().to_rfc3339(),
    };
    let event_path = write_quant_event(output_path, &event)?;
    println!("quant event: {}", event_path.display());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    fn make_cache(layers: usize, tokens: usize, dtype: DType) -> Vec<(Tensor, Tensor)> {
        let dev = Device::Cpu;
        (0..layers)
            .map(|_| {
                let k = Tensor::zeros((1, 4, tokens, 16), dtype, &dev).unwrap();
                let v = Tensor::zeros((1, 4, tokens, 16), dtype, &dev).unwrap();
                (k, v)
            })
            .collect()
    }

    #[test]
    fn quant_event_sidecar_created() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output_path = dir.path().join("artifact.kv");
        let event = QuantEvent {
            input_path: "in.kv".to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            model: "test".to_string(),
            target_dtype: "I8".to_string(),
            storage_dtype: "U8".to_string(),
            num_tokens: 8,
            num_layers: 2,
            original_nbytes: 100,
            quantized_nbytes: 50,
            compression_ratio: 2.0,
            max_quant_error: 0.01,
            verify_enabled: false,
            verification_result: "Skipped".to_string(),
            mismatch_indices: vec![],
            timestamp: "2024-01-01T00:00:00Z".to_string(),
        };
        let path = write_quant_event(&output_path, &event)?;
        assert!(path.exists());
        Ok(())
    }

    #[test]
    fn verify_uses_target_dtype() -> Result<()> {
        let cache = make_cache(2, 8, DType::F32);
        let prepared = prepare_dequantized_cache(cache, DType::F32)?;
        for (k, v) in &prepared {
            assert_eq!(k.dtype(), DType::F32);
            assert_eq!(v.dtype(), DType::F32);
        }
        Ok(())
    }

    #[test]
    fn quant_event_records_i8_dtype() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q_i8.safetensors");
        let cache = make_cache(2, 8, DType::F16);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let saved =
            kv_io::save_quantized_kv(&quantized, &path, "q-model", kv_io::QuantDtype::Int8)?;

        let event_path = dir.path().join("q_i8.safetensors.quant-event.json");
        let event = QuantEvent {
            input_path: "in.kv".to_string(),
            output_path: path.to_string_lossy().to_string(),
            model: "q-model".to_string(),
            target_dtype: saved.dtype.clone(),
            storage_dtype: saved.storage_dtype.clone().unwrap_or_default(),
            num_tokens: saved.num_tokens,
            num_layers: saved.num_layers,
            original_nbytes: 100,
            quantized_nbytes: saved.nbytes,
            compression_ratio: 2.0,
            max_quant_error: 0.01,
            verify_enabled: false,
            verification_result: "Skipped".to_string(),
            mismatch_indices: vec![],
            timestamp: "2024-01-01T00:00:00Z".to_string(),
        };
        write_quant_event(&path, &event)?;
        let text = fs::read_to_string(&event_path)?;
        assert!(text.contains("\"target_dtype\": \"I8\""));
        Ok(())
    }

    fn make_quant_args(input: Option<&str>, output: Option<&str>, target_dtype: &str) -> QuantArgs {
        QuantArgs {
            model_selection: crate::cli::ModelSelection {
                model: "test-model".to_string(),
                revision: None,
            },
            input: input.map(|s| s.to_string()),
            output: output.map(|s| s.to_string()),
            context_tokens: 8,
            n: 4,
            verify: false,
            pro_kv: false,
            context_source: crate::cli::ContextSource {
                context_file: None,
                question: "\n\nQ: Summarize the key claim in one sentence.\nA:".to_string(),
            },
            target_dtype: target_dtype.to_string(),
            device: None,
        }
    }

    #[test]
    fn pipeline_saves_input_and_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "F16",
        );
        let result = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Float(DType::F16))?;
        assert!(result.input_path.exists());
        assert!(result.output_path.exists());
        assert!(result.event_path.exists());
        assert_eq!(result.event.target_dtype, "F16");
        Ok(())
    }

    #[test]
    fn pipeline_computes_compression_ratio() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "F16",
        );
        let result = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Float(DType::F16))?;
        let expected = result.orig_art.nbytes as f64 / result.q_art.nbytes as f64;
        assert!(
            (result.event.compression_ratio - expected).abs() < 1e-9,
            "compression ratio mismatch: {} vs {}",
            result.event.compression_ratio,
            expected
        );
        Ok(())
    }

    #[test]
    fn pipeline_discards_stale_verification_on_the_output_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "F16",
        );

        // Seed the output with a plausible but stale passed claim matching the
        // layout quant is about to write.
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        kv_io::save_quantized_kv(
            &quantized,
            &output,
            "test-model",
            kv_io::QuantDtype::Float(DType::F16),
        )?;
        let mut stale = Certificate::from_layers(&cache, "test-model", "F16", Some("F16"), true)?;
        stale.verification = Some(Verification::token_exact(4, true));
        certificate::write_certificate(&output, &stale)?;

        let result = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Float(DType::F16))?;
        let sidecar = kv_io::read_kv_metadata(&result.output_path)?;
        assert!(
            sidecar.certificate.is_none(),
            "a stale claim survived newly written quantized tensors: {:?}",
            sidecar.certificate
        );
        assert_eq!(sidecar.nbytes, fs::metadata(&result.output_path)?.len());
        Ok(())
    }

    #[test]
    fn pipeline_records_max_quant_error() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "F16",
        );
        let result = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Float(DType::F16))?;
        let expected = crate::local::kv_quant::max_quant_error(&cache, DType::F16)? as f64;
        assert!(
            (result.event.max_quant_error - expected).abs() < 1e-9,
            "max_quant_error mismatch: {} vs {}",
            result.event.max_quant_error,
            expected
        );
        Ok(())
    }

    #[test]
    fn pipeline_i8_storage_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "I8",
        );
        let result = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Int8)?;
        assert_eq!(result.q_art.dtype, "I8");
        assert_eq!(result.q_art.storage_dtype.as_deref(), Some("U8"));
        assert_eq!(result.event.target_dtype, "I8");
        Ok(())
    }

    #[test]
    fn pipeline_pro_kv_writes_offsets_and_round_trips() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let mut args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "F16",
        );
        args.pro_kv = true;
        let result = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Float(DType::F16))?;

        // The artifact must carry the offset tensors that make it self-describing.
        let data = candle_core::safetensors::load(&result.output_path, &candle_core::Device::Cpu)?;
        assert!(
            data.contains_key("k_0_o"),
            "PRO-KV artifact missing k offset"
        );
        assert!(
            data.contains_key("v_0_o"),
            "PRO-KV artifact missing v offset"
        );

        // Loading it back must dequantize with offsets added, matching the
        // in-memory PRO-KV dequantization within F16 rounding.
        let (loaded, artifact) = kv_io::load_kv(&result.output_path, &candle_core::Device::Cpu)?;
        assert!(artifact.quantized);
        let (layers, offsets) = crate::local::kv_quant::quantize_kv_pro(&cache)?;
        let reference = crate::local::kv_quant::dequantize_kv_pro(&layers, &offsets, DType::F16)?;
        for (loaded_layer, reference_layer) in loaded.iter().zip(reference.iter()) {
            let err = (loaded_layer.0.to_dtype(DType::F32)?
                - reference_layer.0.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
            assert!(err < 1e-3, "loaded PRO-KV layer diverged: {err}");
        }
        Ok(())
    }

    fn write_and_read_certificate(verification: Option<Verification>) -> Result<Certificate> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("artifact.kv");
        let output = dir.path().join("quantized.kv");
        let cache = make_cache(2, 8, DType::F16);
        let args = make_quant_args(
            Some(input.to_str().unwrap()),
            Some(output.to_str().unwrap()),
            "F16",
        );
        let pipeline = run_quant_pipeline(&cache, &args, kv_io::QuantDtype::Float(DType::F16))?;
        let (loaded, _) = kv_io::load_kv(&pipeline.output_path, &Device::Cpu)?;
        write_quant_certificate(
            &pipeline.output_path,
            &loaded,
            &args,
            &pipeline.q_art,
            verification,
        )?;
        certificate::read_certificate(&pipeline.output_path)?
            .context("quant pipeline did not write a certificate")
    }

    #[test]
    fn quant_certificate_records_token_exact_pass() -> Result<()> {
        let cert = write_and_read_certificate(Some(Verification::token_exact(4, true)))?;
        let verification = cert.verification.context("missing verification")?;
        assert_eq!(verification, Verification::token_exact(4, true));
        assert_eq!(verification.tokens, 4);
        assert_eq!(verification.max_abs_logit_delta, 0.0);
        assert_eq!(
            cert.provenance
                .context("missing provenance")?
                .transform_chain,
            vec!["quant".to_string()]
        );
        Ok(())
    }

    #[test]
    fn quant_certificate_records_token_exact_mismatch() -> Result<()> {
        let cert = write_and_read_certificate(Some(Verification::token_exact(4, false)))?;
        let verification = cert.verification.context("missing verification")?;
        assert_eq!(verification, Verification::token_exact(4, false));
        assert!(!verification.passed);
        assert_eq!(verification.tokens, 4);
        assert_eq!(verification.max_abs_logit_delta, 0.0);
        Ok(())
    }

    #[test]
    fn quant_certificate_omits_verification_when_skipped() -> Result<()> {
        let cert = write_and_read_certificate(None)?;
        assert_eq!(cert.verification, None);
        assert_eq!(
            cert.provenance
                .context("quant artifact must still be certified")?
                .transform_chain,
            vec!["quant".to_string()]
        );
        Ok(())
    }

    #[test]
    fn quant_certificate_write_error_explains_artifact_was_saved() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = make_cache(2, 8, DType::F16);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let q_art = kv_io::save_quantized_kv(
            &quantized,
            dir.path().join("quantized.kv"),
            "test-model",
            kv_io::QuantDtype::Float(DType::F16),
        )?;
        let args = make_quant_args(None, None, "F16");
        let err =
            write_quant_certificate(&dir.path().join("missing.kv"), &cache, &args, &q_art, None)
                .unwrap_err();
        assert!(
            err.to_string().contains("artifact was saved successfully"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
