use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use sha2::{Digest, Sha256};

use crate::local::certificate::{Certificate, Provenance, write_certificate};
use crate::local::kv_io::{KVArtifact, load_kv, save_kv_with_meta, save_raw_kv, write_meta};
use crate::models::KVCache;

/// The four layout fields a delta must match exactly. Deltas never blend,
/// reorder, or reinterpret KV caches with different layouts.
#[derive(Debug, PartialEq)]
struct Layout {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    dtype: String,
}

/// Hash the exact bytes of an artifact file. The sidecar is deliberately not
/// included: it is rewritten when a certificate is attached, while the tensor
/// bytes are the identity of the artifact a delta was derived from.
fn file_sha256(path: &Path) -> Result<String> {
    let mut reader =
        BufReader::new(File::open(path).with_context(|| format!("opening {}", path.display()))?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Derive and cross-check the layout from both tensor shapes and sidecar
/// metadata so neither a mislabeled sidecar nor a reordered tensor set is
/// accepted as a compatible delta base.
fn layout_of(cache: &KVCache, artifact: &KVArtifact, label: &str) -> Result<Layout> {
    if artifact.quantized {
        bail!("{label} is quantized; deltas require unquantized KV caches");
    }
    let (first_k, first_v) = cache
        .first()
        .with_context(|| format!("{label} has no KV layers"))?;
    let first_dims = first_k.dims4()?;
    let (_, num_kv_heads, tokens, head_dim) = first_dims;
    let tensor_dtype = format!("{:?}", first_k.dtype());
    if tensor_dtype != artifact.dtype {
        bail!(
            "{label} sidecar dtype {} does not match tensor dtype {tensor_dtype}",
            artifact.dtype
        );
    }
    if artifact.num_layers != cache.len() {
        bail!(
            "{label} sidecar declares {} layers but tensors have {}",
            artifact.num_layers,
            cache.len()
        );
    }
    if artifact.num_tokens != tokens {
        bail!(
            "{label} sidecar declares {} tokens but tensors have {tokens}",
            artifact.num_tokens
        );
    }
    for (i, (k, v)) in cache.iter().enumerate() {
        if k.dims4()? != first_dims || v.dims4()? != first_dims {
            bail!("{label} layer {i} does not match the first layer's shape");
        }
        if format!("{:?}", v.dtype()) != tensor_dtype {
            bail!("{label} layer {i} has a mismatched key/value dtype");
        }
    }
    if first_v.dims4()? != first_dims {
        bail!("{label} first layer key/value shapes differ");
    }
    Ok(Layout {
        num_layers: cache.len(),
        num_kv_heads,
        head_dim,
        dtype: artifact.dtype.clone(),
    })
}

fn validate_compatible(
    base: (&KVCache, &KVArtifact),
    other: (&KVCache, &KVArtifact),
    other_label: &str,
) -> Result<()> {
    let (base_cache, base_artifact) = base;
    let (other_cache, other_artifact) = other;
    let base_layout = layout_of(base_cache, base_artifact, "base")?;
    let other_layout = layout_of(other_cache, other_artifact, other_label)?;
    if base_layout != other_layout {
        bail!(
            "layout mismatch between base and {other_label}: base={base_layout:?}, {other_label}={other_layout:?}; \
             deltas require identical num_layers, num_kv_heads, head_dim, and dtype"
        );
    }
    if base_artifact.num_tokens != other_artifact.num_tokens {
        bail!(
            "token count mismatch: base has {} tokens, {other_label} has {}; \
             deltas do not blend or reorder caches with different token counts",
            base_artifact.num_tokens,
            other_artifact.num_tokens
        );
    }
    if base_artifact.model_name != other_artifact.model_name {
        bail!(
            "model mismatch: base is {}, {other_label} is {}; deltas make no cross-model claim",
            base_artifact.model_name,
            other_artifact.model_name
        );
    }
    Ok(())
}

/// Create a delta artifact: the per-layer tensor difference between an
/// unquantized base artifact and a target artifact with the same layout.
pub fn run<P: AsRef<Path>, Q: AsRef<Path>, R: AsRef<Path>>(
    base_path: P,
    target_path: Q,
    out_path: R,
) -> Result<()> {
    let base_path = base_path.as_ref();
    let target_path = target_path.as_ref();
    let out_path = out_path.as_ref();
    let device = Device::Cpu;
    let (base_cache, base_artifact) = load_kv(base_path, &device)
        .with_context(|| format!("loading base {}", base_path.display()))?;
    let (target_cache, target_artifact) = load_kv(target_path, &device)
        .with_context(|| format!("loading target {}", target_path.display()))?;
    validate_compatible(
        (&base_cache, &base_artifact),
        (&target_cache, &target_artifact),
        "target",
    )?;

    eprintln!(
        "warning: deltas apply only to this exact base with an identical layout and token count; they do not blend or reorder caches"
    );
    let base_digest = file_sha256(base_path)?;
    let delta_cache: KVCache = base_cache
        .iter()
        .zip(target_cache.iter())
        .map(|((base_k, base_v), (target_k, target_v))| {
            Ok((target_k.sub(base_k)?, target_v.sub(base_v)?))
        })
        .collect::<Result<_>>()?;

    let mut artifact = KVArtifact {
        model_name: base_artifact.model_name.clone(),
        num_layers: base_artifact.num_layers,
        num_tokens: base_artifact.num_tokens,
        dtype: base_artifact.dtype.clone(),
        storage_dtype: base_artifact.storage_dtype.clone(),
        nbytes: base_artifact.nbytes,
        quantized: false,
        prompt: None,
        tokens: None,
        certificate: None,
        base_digest: Some(base_digest.clone()),
        artifact_kind: "delta".to_string(),
    };
    save_raw_kv(&delta_cache, out_path, &artifact)?;
    // The sidecar written by save_raw_kv is supplied by the caller; refresh the
    // derived byte count now that the delta file exists.
    artifact.nbytes = std::fs::metadata(out_path)?.len();
    write_meta(out_path, &artifact)?;

    let mut certificate = Certificate::from_layers(
        &delta_cache,
        &artifact.model_name,
        &artifact.dtype,
        artifact.storage_dtype.as_deref(),
        false,
    )?;
    certificate.verification = None;
    certificate.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec!["delta".to_string()],
        scrubbed: false,
    });
    write_certificate(out_path, &certificate)?;

    println!(
        "Wrote delta {} ({} layers, {} tokens, base digest {base_digest})",
        out_path.display(),
        delta_cache.len(),
        artifact.num_tokens
    );
    Ok(())
}

/// Apply a delta artifact to its exact base artifact, restoring the base's
/// prompt and token IDs in the resulting sidecar.
pub fn apply<P: AsRef<Path>, Q: AsRef<Path>, R: AsRef<Path>>(
    base_path: P,
    delta_path: Q,
    out_path: R,
) -> Result<()> {
    let base_path = base_path.as_ref();
    let delta_path = delta_path.as_ref();
    let out_path = out_path.as_ref();
    let device = Device::Cpu;
    let (base_cache, base_artifact) = load_kv(base_path, &device)
        .with_context(|| format!("loading base {}", base_path.display()))?;
    let (delta_cache, delta_artifact) = load_kv(delta_path, &device)
        .with_context(|| format!("loading delta {}", delta_path.display()))?;

    if delta_artifact.artifact_kind != "delta" {
        bail!(
            "{} is not a delta artifact (artifact_kind={})",
            delta_path.display(),
            delta_artifact.artifact_kind
        );
    }
    let expected_digest = file_sha256(base_path)?;
    let Some(base_digest) = delta_artifact.base_digest.as_deref() else {
        bail!("delta artifact has no base_digest; refusing to apply it");
    };
    if base_digest != expected_digest {
        bail!(
            "base digest mismatch: delta expects {base_digest}, base file is {expected_digest}; \
             refusing to apply a delta to any other artifact"
        );
    }
    validate_compatible(
        (&base_cache, &base_artifact),
        (&delta_cache, &delta_artifact),
        "delta",
    )?;
    if base_artifact.artifact_kind == "delta" {
        bail!("refusing to apply a delta to another delta artifact");
    }

    eprintln!(
        "warning: delta application requires an exact base with an identical layout and token count; it does not blend or reorder caches"
    );
    let applied_cache: KVCache = base_cache
        .iter()
        .zip(delta_cache.iter())
        .map(|((base_k, base_v), (delta_k, delta_v))| {
            Ok((base_k.add(delta_k)?, base_v.add(delta_v)?))
        })
        .collect::<Result<_>>()?;

    let artifact = save_kv_with_meta(
        &applied_cache,
        out_path,
        &base_artifact.model_name,
        base_artifact.prompt.clone(),
        base_artifact.tokens.clone(),
    )?;

    let mut certificate = Certificate::from_layers(
        &applied_cache,
        &artifact.model_name,
        &artifact.dtype,
        artifact.storage_dtype.as_deref(),
        false,
    )?;
    certificate.verification = None;
    certificate.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec!["apply".to_string()],
        scrubbed: false,
    });
    write_certificate(out_path, &certificate)?;

    println!(
        "Wrote {} ({} layers, {} tokens) by applying {} to {}",
        out_path.display(),
        artifact.num_layers,
        artifact.num_tokens,
        delta_path.display(),
        base_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{apply, run};
    use crate::local::kv_io::{load_kv, save_kv_with_meta};
    use crate::models::KVCache;
    use anyhow::Result;
    use candle_core::{Device, Tensor};
    use std::fs;

    fn deterministic_cache(
        layers: usize,
        tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        offset: f32,
    ) -> KVCache {
        let device = Device::Cpu;
        (0..layers)
            .map(|layer| {
                let len = num_kv_heads * tokens * head_dim;
                let k_values = (0..len)
                    .map(|i| offset + (layer * 100 + i) as f32)
                    .collect::<Vec<_>>();
                let v_values = (0..len)
                    .map(|i| offset + 1_000.0 + (layer * 100 + i) as f32)
                    .collect::<Vec<_>>();
                let shape = (1, num_kv_heads, tokens, head_dim);
                Ok((
                    Tensor::from_vec(k_values, shape, &device)?,
                    Tensor::from_vec(v_values, shape, &device)?,
                ))
            })
            .collect::<Result<KVCache>>()
            .unwrap()
    }

    #[test]
    fn delta_apply_roundtrip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        let delta_path = dir.path().join("delta.kv");
        let applied_path = dir.path().join("applied.kv");

        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        let target = deterministic_cache(2, 4, 2, 4, 8.0);
        save_kv_with_meta(
            &base,
            &base_path,
            "test-model",
            Some("hello world".to_string()),
            Some(vec![1, 2, 3, 4]),
        )?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

        run(&base_path, &target_path, &delta_path)?;
        let (_, delta_artifact) = load_kv(&delta_path, &Device::Cpu)?;
        assert_eq!(delta_artifact.artifact_kind, "delta");
        assert!(delta_artifact.base_digest.is_some());
        assert!(delta_artifact.prompt.is_none());
        assert!(delta_artifact.tokens.is_none());

        apply(&base_path, &delta_path, &applied_path)?;
        let (applied, applied_artifact) = load_kv(&applied_path, &Device::Cpu)?;
        assert_eq!(
            applied_artifact.prompt,
            Some("hello world".to_string()),
            "apply must restore the base prompt so prefix hashes keep working"
        );
        assert_eq!(applied_artifact.tokens, Some(vec![1, 2, 3, 4]));
        assert_eq!(applied.len(), target.len());
        for (i, ((applied_k, applied_v), (target_k, target_v))) in
            applied.iter().zip(target.iter()).enumerate()
        {
            assert_eq!(
                applied_k.flatten_all()?.to_vec1::<f32>()?,
                target_k.flatten_all()?.to_vec1::<f32>()?,
                "layer {i} key tensors differ after delta apply"
            );
            assert_eq!(
                applied_v.flatten_all()?.to_vec1::<f32>()?,
                target_v.flatten_all()?.to_vec1::<f32>()?,
                "layer {i} value tensors differ after delta apply"
            );
        }
        Ok(())
    }

    #[test]
    fn delta_rejects_mismatched_layout() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;

        for (name, heads, dim) in [("heads", 4, 4), ("head_dim", 2, 8)] {
            let target_path = dir.path().join(format!("target_{name}.kv"));
            let delta_path = dir.path().join(format!("delta_{name}.kv"));
            let target = deterministic_cache(2, 4, heads, dim, 8.0);
            save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

            let err = run(&base_path, &target_path, &delta_path)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("layout"),
                "{name} mismatch should report a layout error, got: {err}"
            );
            assert!(
                !delta_path.exists(),
                "no delta should be written on failure"
            );
        }
        Ok(())
    }

    #[test]
    fn delta_rejects_wrong_base_digest() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        let delta_path = dir.path().join("delta.kv");
        let applied_path = dir.path().join("applied.kv");

        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        let target = deterministic_cache(2, 4, 2, 4, 8.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;
        run(&base_path, &target_path, &delta_path)?;

        let meta_path = crate::local::kv_io::KVArtifact::meta_path(&delta_path);
        let mut meta: serde_json::Value = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        meta["base_digest"] = serde_json::json!("00".repeat(32));
        fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)?;

        let err = apply(&base_path, &delta_path, &applied_path)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("digest"),
            "tampered base digest must be rejected, got: {err}"
        );
        assert!(
            !applied_path.exists(),
            "nothing should be written before validation passes"
        );
        Ok(())
    }
}
