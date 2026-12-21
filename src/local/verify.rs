use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::DType;

use crate::cli::VerifyArgs;
use crate::core::output::resolve_output_path;
use crate::local::certificate::{self, Certificate, Provenance, Verification};
use crate::local::continuation::generate;
use crate::local::kv_io;
use crate::local::markers;
use crate::local::prefill::prefill;
use crate::local::tokenize::{encode, encode_for_cache};
use crate::local::transform_write::{self, Tensors, TransformSpec};
use crate::models::KVCache;
use crate::models::engine::{load_model, resolve_revision};

/// Write the cache that a token-exact comparison is about to certify. Any
/// earlier claim at the output path is discarded by the safe write Module
/// before these tensors land.
pub(crate) fn write_verify_artifact(
    cache: &KVCache,
    path: &Path,
    model: &str,
    context: &str,
    ctx_tokens: &[u32],
) -> Result<kv_io::KVArtifact> {
    let first = cache.first().context("verify produced no KV layers")?;
    let dtype = format!("{:?}", first.0.dtype());
    let storage_dtype = dtype.clone();
    transform_write::write_transformed_files(
        TransformSpec {
            output: path,
            inputs: &[],
            model_name: model,
            dtype: &dtype,
            storage_dtype: Some(&storage_dtype),
            quantized: false,
            num_tokens: first.0.dim(2)?,
            prompt: Some(context.to_string()),
            tokens: Some(ctx_tokens.to_vec()),
            artifact_kind: kv_io::default_artifact_kind(),
            base_digest: None,
        },
        Tensors::Raw(cache),
    )
}

pub fn run(args: VerifyArgs) -> Result<()> {
    let mut bundle = load_model(
        &args.model_selection.model,
        &resolve_revision(args.model_selection.revision.as_deref()),
        DType::F16,
    )?;

    let context = if let Some(path) = &args.context_source.context_file {
        fs::read_to_string(path).with_context(|| format!("reading context file {path:?}"))?
    } else {
        ("Retrieval-augmented generation reuses documents across many ".to_string()
            + "queries. Prefilling the same long document repeatedly wastes "
            + "compute. ")
            .repeat(20)
    };
    let question = &args.context_source.question;

    // Cache-side encoding must match hosted prefix search exactly.
    let ctx_tokens = encode_for_cache(&bundle.tokenizer, &context)?;
    let q_tokens = encode(&bundle.tokenizer, question, false)?;

    println!(
        "device={:?}  model={}",
        bundle.device, args.model_selection.model
    );

    // Path A: prefill everything from scratch, then continue.
    bundle.model.clear_kv_cache();
    let full_tokens = [ctx_tokens.clone(), q_tokens.clone()].concat();
    let a = generate(&mut bundle, &full_tokens, 0, args.n)?;

    // Path B: prefill only context, save KV, load KV, continue.
    bundle.model.clear_kv_cache();
    prefill(&mut bundle, &ctx_tokens)?;
    let cache = bundle.model.get_kv_cache()?;
    let kv_path = resolve_output_path("verify", &args.model_selection.model, &args.kv_path, "kv")?;
    if let Some(parent) = kv_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let art = write_verify_artifact(
        &cache,
        &kv_path,
        &args.model_selection.model,
        &context,
        &ctx_tokens,
    )?;
    println!(
        "saved KV: {} tokens, {} layers, {:.1} MB, dtype={}",
        art.num_tokens,
        art.num_layers,
        art.nbytes as f64 / 1e6,
        art.dtype
    );
    println!("KV artifact path: {}", kv_path.display());

    let (cache, _) = kv_io::load_kv(&kv_path, &bundle.device)?;
    let mut cert = Certificate::from_layers(
        &cache,
        &args.model_selection.model,
        &art.dtype,
        art.storage_dtype.as_deref(),
        art.quantized,
    )?;
    cert.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec!["verify".to_string()],
        // verify stores both the context text and its token IDs in the sidecar.
        prompt_stored: markers::from_options(Some(context.as_str()), Some(&ctx_tokens), None)
            .prompt_stored,
        scrubbed: false,
    });
    bundle.model.set_kv_cache(cache)?;
    let b = generate(&mut bundle, &q_tokens, ctx_tokens.len(), args.n)?;

    let mut mismatches: Vec<usize> = Vec::new();
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x != y {
            mismatches.push(i);
        }
    }
    let matched = mismatches.is_empty();
    cert.verification = Some(Verification::token_exact(args.n, matched));
    certificate::write_certificate(&kv_path, &cert).with_context(|| {
        format!(
            "artifact was saved successfully at {} but its certificate could not be written",
            kv_path.display()
        )
    })?;
    let match_count = args.n - mismatches.len();

    let a_text = bundle
        .tokenizer
        .decode(&a, false)
        .map_err(|e| anyhow::anyhow!(e))?;
    let b_text = bundle
        .tokenizer
        .decode(&b, false)
        .map_err(|e| anyhow::anyhow!(e))?;

    println!("\nPath A (scratch): {a_text:?}");
    println!("Path B (kv):      {b_text:?}");
    println!(
        "\ntoken match: {}/{}  ({})",
        match_count,
        args.n,
        if matched { "PASS" } else { "MISMATCH" }
    );

    if !matched {
        let idx_list: Vec<String> = mismatches.iter().map(|i| i.to_string()).collect();
        anyhow::bail!(
            "KV reuse did not match scratch prefill (mismatches at indices: {})",
            idx_list.join(", ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn cache() -> crate::models::KVCache {
        let device = Device::Cpu;
        vec![(
            Tensor::zeros((1, 2, 4, 8), DType::F16, &device).unwrap(),
            Tensor::zeros((1, 2, 4, 8), DType::F16, &device).unwrap(),
        )]
    }

    #[test]
    fn verify_write_discards_stale_verification_before_tensors_land() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("verify.kv");
        let cache = cache();
        kv_io::save_kv_with_meta(&cache, &path, "test-model", None, None)?;
        let mut stale = Certificate::from_layers(&cache, "test-model", "F16", Some("F16"), false)?;
        stale.verification = Some(Verification::token_exact(4, true));
        certificate::write_certificate(&path, &stale)?;

        let written = write_verify_artifact(&cache, &path, "test-model", "context", &[1, 2, 3])?;
        let sidecar = kv_io::read_kv_metadata(&path)?;
        assert!(
            sidecar.certificate.is_none(),
            "verify must not leave an earlier claim attached to rewritten tensors: {:?}",
            sidecar.certificate
        );
        assert_eq!(sidecar.prompt.as_deref(), Some("context"));
        assert_eq!(sidecar.tokens, Some(vec![1, 2, 3]));
        assert_eq!(sidecar.nbytes, written.nbytes);
        assert_eq!(sidecar.nbytes, fs::metadata(&path)?.len());
        Ok(())
    }
}
