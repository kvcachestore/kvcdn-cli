use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};

use crate::local::certificate::{Certificate, Provenance, read_certificate, write_certificate};
use crate::local::kv_io::{KVArtifact, load_kv};
use crate::local::markers;
use crate::local::transform_write::{self, Tensors, TransformSpec};
use crate::models::KVCache;

/// The layout fields a delta must match exactly. Deltas never blend, reorder,
/// or reinterpret KV caches with different layouts.
#[derive(Debug, PartialEq)]
struct Layout {
    batch: usize,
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
    let (batch, num_kv_heads, tokens, head_dim) = first_dims;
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
        batch,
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
    if base_layout.batch != other_layout.batch {
        bail!(
            "batch dimension mismatch: base has batch {}, {other_label} has batch {}; \
             deltas require identical layouts",
            base_layout.batch,
            other_layout.batch
        );
    }
    if base_layout != other_layout {
        bail!(
            "layout mismatch between base and {other_label}: base={base_layout:?}, {other_label}={other_layout:?}; \
             deltas require identical batch, num_layers, num_kv_heads, head_dim, and dtype"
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

/// All delta arithmetic happens in F64 so F16 subtraction/addition cannot
/// overflow or silently lose an ULP. `tensor` must already be F64.
fn require_finite(tensor: &Tensor, dtype: DType, label: &str) -> Result<Vec<f64>> {
    let values = tensor.flatten_all()?.to_vec1::<f64>()?;
    if let Some((i, value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        bail!(
            "delta cannot exactly represent this change in {dtype:?} at {label} element {i} ({value}); \
             save base/target as F32 and retry"
        );
    }
    Ok(values)
}

/// Compute a delta in F64, store it in the base dtype, and immediately prove
/// that applying the stored delta reproduces the target element-for-element.
fn checked_delta(base: &Tensor, target: &Tensor, label: &str) -> Result<Tensor> {
    let dtype = base.dtype();
    let base_f64 = base.to_dtype(DType::F64)?;
    let target_f64 = target.to_dtype(DType::F64)?;
    let delta_f64 = target_f64.sub(&base_f64)?;
    require_finite(&delta_f64, dtype, &format!("{label} delta"))?;

    let stored = delta_f64.to_dtype(dtype)?;
    let stored_f64 = stored.to_dtype(DType::F64)?;
    require_finite(&stored_f64, dtype, &format!("{label} stored delta"))?;

    let reconstructed = base_f64.add(&stored_f64)?.to_dtype(dtype)?;
    let expected = target_f64.flatten_all()?.to_vec1::<f64>()?;
    let actual = reconstructed
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    if actual != expected {
        let mismatch = actual
            .iter()
            .zip(expected.iter())
            .enumerate()
            .find(|(_, (a, e))| a != e);
        let (index, expected_value, actual_value) = match mismatch {
            Some((i, (a, e))) => (i, *e, *a),
            None => bail!(
                "delta cannot exactly represent this change in {dtype:?} at {label}; save base/target as F32 and retry"
            ),
        };
        bail!(
            "delta cannot exactly represent this change in {dtype:?} at {label} element {index}: \
             target {expected_value} reconstructs as {actual_value}; save base/target as F32 and retry"
        );
    }
    Ok(stored)
}

/// Mirror delta creation exactly: add in F64, then cast back to the base dtype.
fn checked_apply(base: &Tensor, delta: &Tensor, label: &str) -> Result<Tensor> {
    let dtype = base.dtype();
    let base_f64 = base.to_dtype(DType::F64)?;
    let delta_f64 = delta.to_dtype(DType::F64)?;
    require_finite(&delta_f64, dtype, &format!("{label} delta"))?;
    let reconstructed = base_f64.add(&delta_f64)?.to_dtype(dtype)?;
    require_finite(
        &reconstructed.to_dtype(DType::F64)?.flatten_all()?,
        dtype,
        &format!("{label} reconstructed value"),
    )?;
    Ok(reconstructed)
}

/// Build a certificate that keeps only the base's model/tokenizer/RoPE
/// identity. Verification evidence and provenance claims never carry over.
fn transformed_certificate(
    cache: &KVCache,
    artifact: &KVArtifact,
    base_certificate: Option<&Certificate>,
    transform: &str,
    prompt_stored: bool,
) -> Result<Certificate> {
    let mut certificate = Certificate::from_layers(
        cache,
        &artifact.model_name,
        &artifact.dtype,
        artifact.storage_dtype.as_deref(),
        false,
    )?;
    if let Some(base) = base_certificate {
        certificate.model_config_sha256 = base.model_config_sha256.clone();
        certificate.tokenizer_sha256 = base.tokenizer_sha256.clone();
        certificate.rope = base.rope.clone();
    }
    certificate.verification = None;
    certificate.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec![transform.to_string()],
        // Deltas store neither prompt text nor token IDs; apply restores the
        // base's sidecar, which may contain prompt text without token IDs.
        prompt_stored,
        scrubbed: false,
    });
    Ok(certificate)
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
    let base_certificate = read_certificate(base_path)?;

    eprintln!(
        "warning: deltas apply only to this exact base with an identical layout and token count; they do not blend or reorder caches"
    );
    let base_digest = file_sha256(base_path)?;
    let delta_cache: KVCache = base_cache
        .iter()
        .zip(target_cache.iter())
        .enumerate()
        .map(|(i, ((base_k, base_v), (target_k, target_v)))| {
            Ok((
                checked_delta(base_k, target_k, &format!("layer {i} key"))?,
                checked_delta(base_v, target_v, &format!("layer {i} value"))?,
            ))
        })
        .collect::<Result<_>>()?;
    // Deltas are stored in the base dtype, preserving layout identity. Report
    // the dtype actually present in the written tensors, not the old sidecar.
    let storage_dtype = Some(format!("{:?}", delta_cache[0].0.dtype()));

    // One safe write discards any earlier claim before the delta tensors land
    // and writes derived sidecar values (including nbytes) exactly once.
    let artifact = transform_write::write_transformed_files(
        TransformSpec {
            output: out_path,
            inputs: &[base_path, target_path],
            model_name: &base_artifact.model_name,
            dtype: &base_artifact.dtype,
            storage_dtype: storage_dtype.as_deref(),
            quantized: false,
            num_tokens: base_artifact.num_tokens,
            prompt: None,
            tokens: None,
            artifact_kind: "delta".to_string(),
            base_digest: Some(base_digest.clone()),
        },
        Tensors::Raw(&delta_cache),
    )?;

    let certificate = transformed_certificate(
        &delta_cache,
        &artifact,
        base_certificate.as_ref(),
        "delta",
        markers::observed(false, false, None).prompt_stored,
    )?;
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

    if base_artifact.artifact_kind == "delta" {
        bail!("refusing to apply a delta to another delta artifact");
    }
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
    let base_certificate = read_certificate(base_path)?;

    eprintln!(
        "warning: delta application requires an exact base with an identical layout and token count; it does not blend or reorder caches"
    );
    let applied_cache: KVCache = base_cache
        .iter()
        .zip(delta_cache.iter())
        .enumerate()
        .map(|(i, ((base_k, base_v), (delta_k, delta_v)))| {
            Ok((
                checked_apply(base_k, delta_k, &format!("layer {i} key"))?,
                checked_apply(base_v, delta_v, &format!("layer {i} value"))?,
            ))
        })
        .collect::<Result<_>>()?;

    // Exact-base validation above ran before any tensor transform; the safe
    // write operation now clears earlier claims before bytes land.
    let artifact = transform_write::write_transformed_files(
        TransformSpec {
            output: out_path,
            inputs: &[base_path, delta_path],
            model_name: &base_artifact.model_name,
            dtype: &base_artifact.dtype,
            storage_dtype: Some(base_artifact.dtype.as_str()),
            quantized: false,
            num_tokens: base_artifact.num_tokens,
            prompt: base_artifact.prompt.clone(),
            tokens: base_artifact.tokens.clone(),
            artifact_kind: crate::local::kv_io::default_artifact_kind(),
            base_digest: None,
        },
        Tensors::Raw(&applied_cache),
    )?;

    let applied_prompt_stored = markers::from_options(
        base_artifact.prompt.as_deref(),
        base_artifact.tokens.as_deref(),
        None,
    )
    .prompt_stored;
    let certificate = transformed_certificate(
        &applied_cache,
        &artifact,
        base_certificate.as_ref(),
        "apply",
        applied_prompt_stored,
    )?;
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
    use super::{apply, file_sha256, run};
    use crate::local::certificate::{
        Certificate, Provenance, RopeCertificate, Verification, write_certificate,
    };
    use crate::local::kv_io::{QuantDtype, load_kv, save_kv_with_meta, save_quantized_kv};
    use crate::local::kv_quant;
    use crate::models::KVCache;
    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};
    use sha2::{Digest, Sha256};
    use std::fs;

    fn shaped_cache(
        dtype: DType,
        layers: usize,
        batch: usize,
        num_kv_heads: usize,
        tokens: usize,
        head_dim: usize,
        offset: f32,
    ) -> Result<KVCache> {
        let device = Device::Cpu;
        (0..layers)
            .map(|layer| {
                let len = batch * num_kv_heads * tokens * head_dim;
                let k_values = (0..len)
                    .map(|i| offset + (layer * 100 + i) as f32)
                    .collect::<Vec<_>>();
                let v_values = (0..len)
                    .map(|i| offset + 1_000.0 + (layer * 100 + i) as f32)
                    .collect::<Vec<_>>();
                let shape = (batch, num_kv_heads, tokens, head_dim);
                Ok((
                    Tensor::from_vec(k_values, shape, &device)?.to_dtype(dtype)?,
                    Tensor::from_vec(v_values, shape, &device)?.to_dtype(dtype)?,
                ))
            })
            .collect()
    }

    fn deterministic_cache(
        layers: usize,
        tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        offset: f32,
    ) -> KVCache {
        shaped_cache(
            DType::F32,
            layers,
            1,
            num_kv_heads,
            tokens,
            head_dim,
            offset,
        )
        .unwrap()
    }

    fn constant_f16_cache(value: f32) -> Result<KVCache> {
        let device = Device::Cpu;
        let k = Tensor::from_vec(vec![value], (1, 1, 1, 1), &device)?.to_dtype(DType::F16)?;
        let v = k.clone();
        Ok(vec![(k, v)])
    }

    /// Read any float dtype as F32 so F16 and F32 caches compare uniformly.
    fn values(tensor: &Tensor) -> Result<Vec<f32>> {
        Ok(tensor
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    /// A deliberately over-claimed certificate: none of its identity fields or
    /// verification/provenance claims may leak into a delta or apply output.
    fn over_claimed_certificate(cache: &KVCache) -> Result<Certificate> {
        let mut cert = Certificate::from_layers(cache, "test-model", "F32", Some("F32"), false)?;
        cert.model_config_sha256 = Some("model-hash".to_string());
        cert.tokenizer_sha256 = Some("tokenizer-hash".to_string());
        cert.rope = Some(RopeCertificate {
            head_dim: 4,
            rope_theta: 10_000.0,
            rope_scaling: Some(serde_json::json!({"type": "llama3", "factor": 8.0})),
        });
        cert.verification = Some(Verification::token_exact(16, true));
        cert.provenance = Some(Provenance {
            source: Some("source-model".to_string()),
            license: Some("Apache-2.0".to_string()),
            transform_chain: vec!["stale".to_string()],
            prompt_stored: false,
            scrubbed: true,
        });
        Ok(cert)
    }

    fn assert_identity_carried(cert: &Certificate, base_cert: &Certificate) {
        assert_eq!(cert.model_name, base_cert.model_name);
        assert_eq!(
            cert.model_config_sha256, base_cert.model_config_sha256,
            "model config hash must identify the same base model"
        );
        assert_eq!(cert.tokenizer_sha256, base_cert.tokenizer_sha256);
        assert_eq!(cert.rope, base_cert.rope);
        assert_eq!(
            cert.verification, None,
            "no verification evidence may be fabricated"
        );
        let provenance = cert.provenance.as_ref().expect("transform provenance");
        assert!(!provenance.scrubbed);
        assert_eq!(provenance.source, None);
        assert_eq!(provenance.license, None);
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
        let base_cert = over_claimed_certificate(&base)?;
        save_kv_with_meta(
            &base,
            &base_path,
            "test-model",
            Some("hello world".to_string()),
            Some(vec![1, 2, 3, 4]),
        )?;
        write_certificate(&base_path, &base_cert)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

        run(&base_path, &target_path, &delta_path)?;
        let (_, delta_artifact) = load_kv(&delta_path, &Device::Cpu)?;
        assert_eq!(delta_artifact.artifact_kind, "delta");
        let expected_digest = hex::encode(Sha256::digest(fs::read(&base_path)?));
        assert_eq!(
            delta_artifact.base_digest.as_deref(),
            Some(expected_digest.as_str())
        );
        assert_eq!(
            delta_artifact.nbytes,
            fs::metadata(&delta_path)?.len(),
            "sidecar nbytes must match the written file"
        );
        assert!(delta_artifact.prompt.is_none());
        assert!(delta_artifact.tokens.is_none());
        let delta_cert = delta_artifact
            .certificate
            .as_ref()
            .expect("delta certificate");
        assert_identity_carried(delta_cert, &base_cert);
        assert_eq!(
            delta_cert.provenance.as_ref().unwrap().transform_chain,
            vec!["delta".to_string()]
        );
        assert!(
            !delta_cert.provenance.as_ref().unwrap().prompt_stored,
            "deltas carry no token IDs"
        );

        apply(&base_path, &delta_path, &applied_path)?;
        let (applied, applied_artifact) = load_kv(&applied_path, &Device::Cpu)?;
        assert_eq!(
            applied_artifact.prompt,
            Some("hello world".to_string()),
            "apply must restore the base prompt so prefix hashes keep working"
        );
        assert_eq!(applied_artifact.tokens, Some(vec![1, 2, 3, 4]));
        assert_eq!(applied_artifact.artifact_kind, "artifact");
        let applied_cert = applied_artifact
            .certificate
            .as_ref()
            .expect("apply certificate");
        assert_identity_carried(applied_cert, &base_cert);
        assert_eq!(
            applied_cert.provenance.as_ref().unwrap().transform_chain,
            vec!["apply".to_string()]
        );
        assert!(
            applied_cert.provenance.as_ref().unwrap().prompt_stored,
            "apply restores the base token IDs"
        );
        assert_eq!(applied.len(), target.len());
        for (i, ((applied_k, applied_v), (target_k, target_v))) in
            applied.iter().zip(target.iter()).enumerate()
        {
            assert_eq!(
                values(applied_k)?,
                values(target_k)?,
                "layer {i} key tensors differ after delta apply"
            );
            assert_eq!(
                values(applied_v)?,
                values(target_v)?,
                "layer {i} value tensors differ after delta apply"
            );
        }
        Ok(())
    }

    #[test]
    fn apply_marks_prompt_only_base_as_storing_prompt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("prompt_only_base.kv");
        let target_path = dir.path().join("prompt_only_target.kv");
        let delta_path = dir.path().join("prompt_only_delta.kv");
        let applied_path = dir.path().join("prompt_only_applied.kv");
        let base = deterministic_cache(1, 4, 2, 4, 0.0);
        let target = deterministic_cache(1, 4, 2, 4, 8.0);
        save_kv_with_meta(
            &base,
            &base_path,
            "test-model",
            Some("prompt text only".to_string()),
            None,
        )?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

        run(&base_path, &target_path, &delta_path)?;
        apply(&base_path, &delta_path, &applied_path)?;

        let (_, applied_artifact) = load_kv(&applied_path, &Device::Cpu)?;
        assert_eq!(applied_artifact.prompt.as_deref(), Some("prompt text only"));
        assert_eq!(applied_artifact.tokens, None);
        let provenance = applied_artifact
            .certificate
            .as_ref()
            .and_then(|cert| cert.provenance.as_ref())
            .expect("apply provenance");
        assert!(
            provenance.prompt_stored,
            "restoring prompt text must set prompt_stored even without token IDs"
        );
        assert!(!provenance.scrubbed);
        Ok(())
    }

    #[test]
    fn apply_marks_empty_token_vector_as_stored_prompt_data() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("empty_base.kv");
        let target_path = dir.path().join("empty_target.kv");
        let delta_path = dir.path().join("empty_delta.kv");
        let applied_path = dir.path().join("empty_applied.kv");
        let base = deterministic_cache(1, 4, 2, 4, 0.0);
        let target = deterministic_cache(1, 4, 2, 4, 8.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, Some(Vec::new()))?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

        run(&base_path, &target_path, &delta_path)?;
        apply(&base_path, &delta_path, &applied_path)?;

        let (_, applied_artifact) = load_kv(&applied_path, &Device::Cpu)?;
        assert_eq!(applied_artifact.tokens, Some(Vec::new()));
        let provenance = applied_artifact
            .certificate
            .as_ref()
            .and_then(|cert| cert.provenance.as_ref())
            .expect("apply provenance");
        assert!(
            provenance.prompt_stored,
            "presence of an empty token vector must still set the marker"
        );
        Ok(())
    }

    #[test]
    fn f16_extreme_delta_is_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("f16_base.kv");
        let target_path = dir.path().join("f16_target.kv");
        let delta_path = dir.path().join("f16_delta.kv");
        save_kv_with_meta(
            &constant_f16_cache(65504.0)?,
            &base_path,
            "test-model",
            None,
            None,
        )?;
        save_kv_with_meta(
            &constant_f16_cache(-65504.0)?,
            &target_path,
            "test-model",
            None,
            None,
        )?;

        let err = run(&base_path, &target_path, &delta_path)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("F16") && err.contains("exactly represent"),
            "expected actionable F16 precision error, got: {err}"
        );
        assert!(
            !delta_path.exists(),
            "no unrepresentable delta may be written"
        );
        Ok(())
    }

    #[test]
    fn f16_delta_apply_roundtrip_exact() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("f16_base.kv");
        let target_path = dir.path().join("f16_target.kv");
        let delta_path = dir.path().join("f16_delta.kv");
        let applied_path = dir.path().join("f16_applied.kv");
        let base = shaped_cache(DType::F16, 1, 1, 2, 4, 4, 0.0)?;
        let target = shaped_cache(DType::F16, 1, 1, 2, 4, 4, 8.0)?;
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

        run(&base_path, &target_path, &delta_path)?;
        let (delta_cache, delta_artifact) = load_kv(&delta_path, &Device::Cpu)?;
        assert_eq!(delta_artifact.dtype, "F16");
        assert_eq!(
            format!("{:?}", delta_cache[0].0.dtype()),
            "F16",
            "deltas must be stored in the base dtype"
        );
        apply(&base_path, &delta_path, &applied_path)?;
        let (applied, _) = load_kv(&applied_path, &Device::Cpu)?;
        for (i, ((applied_k, applied_v), (target_k, target_v))) in
            applied.iter().zip(target.iter()).enumerate()
        {
            assert_eq!(
                values(applied_k)?,
                values(target_k)?,
                "F16 layer {i} key tensors differ after delta apply"
            );
            assert_eq!(
                values(applied_v)?,
                values(target_v)?,
                "F16 layer {i} value tensors differ after delta apply"
            );
        }
        Ok(())
    }

    #[test]
    fn f32_delta_apply_roundtrip_exact() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("f32_base.kv");
        let target_path = dir.path().join("f32_target.kv");
        let delta_path = dir.path().join("f32_delta.kv");
        let applied_path = dir.path().join("f32_applied.kv");
        let base = shaped_cache(DType::F32, 1, 1, 2, 4, 4, 0.0)?;
        let target = shaped_cache(DType::F32, 1, 1, 2, 4, 4, 8.0)?;
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;

        run(&base_path, &target_path, &delta_path)?;
        apply(&base_path, &delta_path, &applied_path)?;
        let (applied, _) = load_kv(&applied_path, &Device::Cpu)?;
        for (i, ((applied_k, applied_v), (target_k, target_v))) in
            applied.iter().zip(target.iter()).enumerate()
        {
            assert_eq!(
                values(applied_k)?,
                values(target_k)?,
                "F32 layer {i} key tensors differ after delta apply"
            );
            assert_eq!(
                values(applied_v)?,
                values(target_v)?,
                "F32 layer {i} value tensors differ after delta apply"
            );
        }
        Ok(())
    }

    #[test]
    fn apply_discards_stale_verification_on_a_certified_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        let delta_path = dir.path().join("delta.kv");
        let output_path = dir.path().join("certified_output.kv");
        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        let target = deterministic_cache(2, 4, 2, 4, 8.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;
        run(&base_path, &target_path, &delta_path)?;

        save_kv_with_meta(&base, &output_path, "test-model", None, None)?;
        write_certificate(&output_path, &over_claimed_certificate(&base)?)?;

        apply(&base_path, &delta_path, &output_path)?;
        let applied = crate::local::kv_io::read_kv_metadata(&output_path)?;
        let cert = applied.certificate.expect("fresh apply certificate");
        assert_eq!(
            cert.verification, None,
            "an earlier claim must never survive rewritten tensors"
        );
        assert_eq!(
            cert.provenance.as_ref().unwrap().transform_chain,
            vec!["apply".to_string()]
        );
        assert_eq!(applied.nbytes, fs::metadata(&output_path)?.len());
        Ok(())
    }

    #[test]
    fn delta_create_discards_stale_verification_on_a_certified_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        let delta_path = dir.path().join("certified_delta.kv");
        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        let target = deterministic_cache(2, 4, 2, 4, 8.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;
        save_kv_with_meta(&base, &delta_path, "test-model", None, None)?;
        write_certificate(&delta_path, &over_claimed_certificate(&base)?)?;

        run(&base_path, &target_path, &delta_path)?;
        let delta = crate::local::kv_io::read_kv_metadata(&delta_path)?;
        let cert = delta.certificate.expect("fresh delta certificate");
        assert_eq!(cert.verification, None);
        assert_eq!(
            delta.nbytes,
            fs::metadata(&delta_path)?.len(),
            "derived nbytes must be written once with the final sidecar"
        );
        Ok(())
    }

    #[test]
    fn apply_validates_the_exact_base_before_writing_any_tensors() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let other_base = dir.path().join("other_base.kv");
        let target_path = dir.path().join("target.kv");
        let delta_path = dir.path().join("delta.kv");
        let output_path = dir.path().join("never_written.kv");
        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        let other = deterministic_cache(2, 4, 2, 4, 4.0);
        let target = deterministic_cache(2, 4, 2, 4, 8.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&other, &other_base, "test-model", None, None)?;
        save_kv_with_meta(&target, &target_path, "test-model", None, None)?;
        run(&base_path, &target_path, &delta_path)?;

        let err = apply(&other_base, &delta_path, &output_path)
            .unwrap_err()
            .to_string();
        assert!(err.contains("base digest mismatch"), "got: {err}");
        assert!(
            !output_path.exists(),
            "no output may be written before exact-base validation"
        );
        Ok(())
    }

    #[test]
    fn apply_rejects_non_delta_artifact() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let plain_path = dir.path().join("plain.kv");
        let base = deterministic_cache(2, 4, 2, 4, 0.0);
        save_kv_with_meta(&base, &base_path, "test-model", None, None)?;
        save_kv_with_meta(&base, &plain_path, "test-model", None, None)?;

        let err = apply(&base_path, &plain_path, dir.path().join("out.kv"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not a delta"),
            "ordinary artifacts must be rejected as deltas, got: {err}"
        );
        Ok(())
    }

    #[test]
    fn apply_rejects_delta_as_base() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        let delta_path = dir.path().join("delta.kv");
        save_kv_with_meta(
            &deterministic_cache(2, 4, 2, 4, 0.0),
            &base_path,
            "test-model",
            None,
            None,
        )?;
        save_kv_with_meta(
            &deterministic_cache(2, 4, 2, 4, 8.0),
            &target_path,
            "test-model",
            None,
            None,
        )?;
        run(&base_path, &target_path, &delta_path)?;

        let err = apply(&delta_path, &delta_path, dir.path().join("out.kv"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("another delta"),
            "a delta must not be used as the base, got: {err}"
        );
        Ok(())
    }

    #[test]
    fn delta_rejects_token_count_mismatch() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        save_kv_with_meta(
            &deterministic_cache(1, 4, 2, 4, 0.0),
            &base_path,
            "test-model",
            None,
            None,
        )?;
        save_kv_with_meta(
            &deterministic_cache(1, 5, 2, 4, 8.0),
            &target_path,
            "test-model",
            None,
            None,
        )?;

        let err = run(&base_path, &target_path, dir.path().join("delta.kv"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("token count"),
            "token count mismatch must be rejected, got: {err}"
        );
        Ok(())
    }

    #[test]
    fn delta_rejects_model_name_mismatch() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        save_kv_with_meta(
            &deterministic_cache(1, 4, 2, 4, 0.0),
            &base_path,
            "model-a",
            None,
            None,
        )?;
        save_kv_with_meta(
            &deterministic_cache(1, 4, 2, 4, 8.0),
            &target_path,
            "model-b",
            None,
            None,
        )?;

        let err = run(&base_path, &target_path, dir.path().join("delta.kv"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model"),
            "cross-model deltas must be rejected, got: {err}"
        );
        Ok(())
    }

    #[test]
    fn delta_rejects_quantized_input() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        let plain = deterministic_cache(1, 4, 2, 4, 0.0);
        let quantized = kv_quant::quantize_kv(&plain)?;
        save_quantized_kv(
            &quantized,
            &base_path,
            "test-model",
            QuantDtype::Float(DType::F16),
        )?;
        save_kv_with_meta(
            &deterministic_cache(1, 4, 2, 4, 8.0),
            &target_path,
            "test-model",
            None,
            None,
        )?;

        let err = run(&base_path, &target_path, dir.path().join("delta.kv"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("quantized"),
            "quantized inputs must be rejected, got: {err}"
        );
        Ok(())
    }

    #[test]
    fn delta_rejects_batch_dimension_mismatch() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.kv");
        let target_path = dir.path().join("target.kv");
        save_kv_with_meta(
            &shaped_cache(DType::F32, 1, 1, 2, 4, 4, 0.0)?,
            &base_path,
            "test-model",
            None,
            None,
        )?;
        save_kv_with_meta(
            &shaped_cache(DType::F32, 1, 2, 2, 4, 4, 8.0)?,
            &target_path,
            "test-model",
            None,
            None,
        )?;

        let err = run(&base_path, &target_path, dir.path().join("delta.kv"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("batch"),
            "batch dimension mismatch must be rejected, got: {err}"
        );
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

    #[test]
    fn file_sha256_matches_standard_sha256() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("hash.kv");
        fs::write(&path, b"delta bytes")?;
        assert_eq!(
            file_sha256(&path)?,
            hex::encode(Sha256::digest(b"delta bytes"))
        );
        Ok(())
    }
}
