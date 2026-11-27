use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::local::kv_io::{self, read_meta, write_meta};
use crate::models::{Cache, KVCache};

/// Version of the compatibility certificate schema written by this build.
pub const CERTIFICATE_SCHEMA: u8 = 1;

/// Refuse to overwrite an artifact that already carries a verification claim:
/// saving transformed tensors would leave the old certificate attached to new
/// data if writing the replacement certificate failed.
pub(crate) fn ensure_output_is_not_certified(path: &Path) -> Result<()> {
    if read_certificate(path)?.is_some() {
        bail!(
            "refusing to overwrite already certified artifact at {}; use a new output path or scrub its certificate first",
            path.display()
        );
    }
    Ok(())
}

/// Versioned compatibility certificate stored in a KV artifact's JSON sidecar.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Certificate {
    pub schema: u8,
    pub model_name: String,
    #[serde(default)]
    pub model_config_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    pub kv_layout: KvLayout,
    #[serde(default)]
    pub rope: Option<RopeCertificate>,
    pub dtype: String,
    #[serde(default)]
    pub storage_dtype: Option<String>,
    pub quantized: bool,
    #[serde(default)]
    pub verification: Option<Verification>,
    #[serde(default)]
    pub provenance: Option<Provenance>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct KvLayout {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RopeCertificate {
    pub head_dim: usize,
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Verification {
    pub method: String,
    pub passed: bool,
    pub tokens: usize,
    #[serde(default)]
    pub max_abs_logit_delta: f64,
}

impl Verification {
    /// Record a token-exact continuation comparison. No logits were measured,
    /// so the logit-delta field is left at its neutral default.
    pub fn token_exact(n: usize, matched: bool) -> Self {
        Self {
            method: "token_exact".to_string(),
            passed: matched,
            tokens: n,
            max_abs_logit_delta: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Provenance {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub transform_chain: Vec<String>,
    /// True when the artifact sidecar carries (or carried) prompt text or
    /// token IDs. Set truthfully by writers; older sidecars default to false.
    #[serde(default)]
    pub prompt_stored: bool,
    #[serde(default)]
    pub scrubbed: bool,
}

/// Derive the effective sidecar prompt state from *observed* sidecar contents
/// plus the provenance claim. Observed data is authoritative: a self-reported
/// `scrubbed` marker cannot hide prompt text or token IDs still present in the
/// sidecar.
pub fn prompt_state(
    has_prompt: bool,
    has_tokens: bool,
    provenance: Option<&Provenance>,
) -> (bool, bool) {
    let stored_now = has_prompt || has_tokens;
    (
        stored_now || provenance.is_some_and(|provenance| provenance.prompt_stored),
        !stored_now && provenance.is_some_and(|provenance| provenance.scrubbed),
    )
}

impl Certificate {
    /// Build a minimal certificate from raw KV layers, deriving the layout
    /// from the first layer's tensor dims. Optional sections are left unset
    /// for callers to fill in (model/tokenizer hashes, RoPE, verification,
    /// provenance).
    pub fn from_layers(
        cache: &KVCache,
        model_name: &str,
        dtype: &str,
        storage_dtype: Option<&str>,
        quantized: bool,
    ) -> Result<Self> {
        let (first_k, _) = cache
            .first()
            .context("cannot certify a KV cache with no layers")?;
        let (_, num_kv_heads, _, head_dim) = first_k.dims4()?;
        Ok(Self {
            schema: CERTIFICATE_SCHEMA,
            model_name: model_name.to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: cache.len(),
                num_kv_heads,
                head_dim,
            },
            rope: None,
            dtype: dtype.to_string(),
            storage_dtype: storage_dtype.map(str::to_string),
            quantized,
            verification: None,
            provenance: None,
        })
    }

    /// Build a minimal certificate from the typed cache layout and artifact
    /// dtype information. Optional sections are left unset for callers to fill
    /// in (model/tokenizer hashes, RoPE, verification, provenance).
    pub fn from_cache(
        cache: &Cache,
        model_name: &str,
        dtype: &str,
        storage_dtype: Option<&str>,
        quantized: bool,
    ) -> Certificate {
        Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: model_name.to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: cache.num_layers(),
                num_kv_heads: cache.layout.num_kv_heads,
                head_dim: cache.layout.head_dim,
            },
            rope: None,
            dtype: dtype.to_string(),
            storage_dtype: storage_dtype.map(str::to_string),
            quantized,
            verification: None,
            provenance: None,
        }
    }
}

/// Attach a certificate to the JSON sidecar of the artifact at `path`.
/// Existing sidecar metadata is preserved. If the sidecar is missing but the
/// artifact exists, its metadata is recovered from the safetensors header.
/// With neither present there is nothing to certify, so this errors.
pub fn write_certificate<P: AsRef<Path>>(path: P, certificate: &Certificate) -> Result<()> {
    let path = path.as_ref();
    let mut artifact = match read_meta(path)? {
        Some(artifact) => artifact,
        None if path.exists() => kv_io::read_kv_metadata(path)?,
        None => anyhow::bail!("no artifact or sidecar found at {}", path.display()),
    };
    artifact.certificate = Some(certificate.clone());
    write_meta(path, &artifact)
}

/// Read the compatibility certificate from the JSON sidecar at `path`.
/// Returns `None` for artifacts without a sidecar or without a certificate.
/// Sidecar read/parse failures and unsupported schema versions are errors.
pub fn read_certificate<P: AsRef<Path>>(path: P) -> Result<Option<Certificate>> {
    let Some(artifact) = read_meta(path)? else {
        return Ok(None);
    };
    let Some(certificate) = artifact.certificate else {
        return Ok(None);
    };
    if certificate.schema == 0 || certificate.schema > CERTIFICATE_SCHEMA {
        anyhow::bail!(
            "unsupported certificate schema {} (expected 1..={})",
            certificate.schema,
            CERTIFICATE_SCHEMA
        );
    }
    Ok(Some(certificate))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};

    use super::{
        CERTIFICATE_SCHEMA, Certificate, KvLayout, Provenance, RopeCertificate, Verification,
        prompt_state, read_certificate, write_certificate,
    };
    use crate::local::kv_io::{self, KVArtifact, QuantDtype};
    use crate::local::kv_quant;
    use crate::models::{Cache, CacheLayout};

    fn sample_certificate() -> Certificate {
        Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: Some("model-hash".to_string()),
            tokenizer_sha256: Some("tokenizer-hash".to_string()),
            kv_layout: KvLayout {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 8,
            },
            rope: Some(RopeCertificate {
                head_dim: 8,
                rope_theta: 10_000.0,
                rope_scaling: Some(serde_json::json!({"type": "llama3", "factor": 8.0})),
            }),
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            verification: Some(Verification {
                method: "logit-delta".to_string(),
                passed: true,
                tokens: 32,
                max_abs_logit_delta: 0.001,
            }),
            provenance: Some(Provenance {
                source: Some("source-model".to_string()),
                license: Some("Apache-2.0".to_string()),
                transform_chain: vec!["quantize:I8".to_string()],
                prompt_stored: false,
                scrubbed: true,
            }),
        }
    }

    fn make_cache(layers: usize) -> candle_core::Result<Vec<(Tensor, Tensor)>> {
        let device = Device::Cpu;
        (0..layers)
            .map(|_| {
                Ok((
                    Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
                    Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
                ))
            })
            .collect()
    }

    #[test]
    fn certificate_round_trips_through_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("artifact.kv");
        let cert = sample_certificate();
        let saved = kv_io::save_kv_with_meta(
            &make_cache(cert.kv_layout.num_layers)?,
            &path,
            &cert.model_name,
            Some("original prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        assert_eq!(saved.certificate, None);

        write_certificate(&path, &cert)?;

        assert_eq!(read_certificate(&path)?, Some(cert.clone()));
        let meta = kv_io::read_kv_metadata(&path)?;
        assert_eq!(meta.certificate, Some(cert));
        assert_eq!(meta.model_name, "test-model");
        assert_eq!(meta.num_layers, 2);
        assert_eq!(meta.num_tokens, 3);
        assert_eq!(meta.nbytes, saved.nbytes);
        assert_eq!(meta.prompt, Some("original prompt".to_string()));
        Ok(())
    }

    #[test]
    fn write_certificate_derives_sidecar_from_safetensors_header() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("header.kv");
        let saved = kv_io::save_kv_with_meta(&make_cache(2)?, &path, "test-model", None, None)?;
        fs::remove_file(KVArtifact::meta_path(&path))?;
        assert_eq!(read_certificate(&path)?, None);

        let cert = sample_certificate();
        write_certificate(&path, &cert)?;

        let meta = kv_io::read_kv_metadata(&path)?;
        assert_eq!(meta.certificate, Some(cert));
        assert_eq!(meta.model_name, "unknown");
        assert_eq!(meta.num_layers, 2);
        assert_eq!(meta.num_tokens, 3);
        assert_eq!(meta.nbytes, saved.nbytes);
        assert_eq!(meta.dtype, "F16");
        assert_eq!(meta.storage_dtype, None);
        Ok(())
    }

    #[test]
    fn write_certificate_without_artifact_or_sidecar_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing.kv");
        let err = write_certificate(&path, &sample_certificate()).unwrap_err();
        assert!(
            err.to_string().contains("no artifact"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn prompt_state_observed_data_overrides_scrubbed_claim() {
        let marker = Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored: true,
            scrubbed: true,
        };
        assert_eq!(prompt_state(true, false, Some(&marker)), (true, false));
        assert_eq!(prompt_state(false, true, Some(&marker)), (true, false));
        assert_eq!(prompt_state(false, false, Some(&marker)), (true, true));
        assert_eq!(prompt_state(false, false, None), (false, false));
        assert_eq!(prompt_state(true, true, None), (true, false));
    }

    #[test]
    fn legacy_sidecar_without_certificate_deserializes() -> Result<()> {
        let legacy = r#"{
            "model_name": "legacy-model",
            "num_layers": 2,
            "num_tokens": 7,
            "dtype": "F16",
            "storage_dtype": "F16",
            "nbytes": 1234,
            "quantized": false
        }"#;
        let artifact: KVArtifact = serde_json::from_str(legacy)?;
        assert_eq!(artifact.certificate, None);
        assert_eq!(artifact.model_name, "legacy-model");

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy.kv");
        fs::write(dir.path().join("legacy.kv.json"), legacy)?;
        assert_eq!(read_certificate(&path)?, None);
        assert_eq!(read_certificate(&dir.path().join("missing.kv"))?, None);
        Ok(())
    }

    #[test]
    fn legacy_provenance_without_prompt_stored_defaults_to_false() -> Result<()> {
        let legacy = r#"{
            "schema": 1,
            "model_name": "legacy-model",
            "kv_layout": {"num_layers": 1, "num_kv_heads": 2, "head_dim": 8},
            "dtype": "F16",
            "quantized": false,
            "provenance": {
                "source": "source-model",
                "transform_chain": ["quantize:I8"],
                "scrubbed": false
            }
        }"#;
        let cert: Certificate = serde_json::from_str(legacy)?;
        let provenance = cert.provenance.expect("legacy provenance");
        assert!(!provenance.prompt_stored);
        assert!(!provenance.scrubbed);
        assert_eq!(provenance.transform_chain, vec!["quantize:I8".to_string()]);
        Ok(())
    }

    #[test]
    fn read_certificate_rejects_malformed_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("malformed.kv");
        fs::write(KVArtifact::meta_path(&path), "{not json")?;
        assert!(read_certificate(&path).is_err());
        Ok(())
    }

    #[test]
    fn read_certificate_rejects_invalid_schema() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("schema.kv");
        kv_io::save_kv_with_meta(&make_cache(2)?, &path, "test-model", None, None)?;
        let meta_path = KVArtifact::meta_path(&path);

        for bad_schema in [0u8, CERTIFICATE_SCHEMA + 1] {
            let mut artifact: KVArtifact = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
            let mut cert = sample_certificate();
            cert.schema = bad_schema;
            artifact.certificate = Some(cert);
            fs::write(&meta_path, serde_json::to_vec_pretty(&artifact)?)?;

            let err = read_certificate(&path).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("unsupported certificate schema"),
                "unexpected error for schema {bad_schema}: {msg}"
            );
            assert!(
                msg.contains(&bad_schema.to_string()),
                "error does not name schema {bad_schema}: {msg}"
            );
        }
        Ok(())
    }

    #[test]
    fn save_paths_preserve_only_matching_certificates() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = make_cache(2)?;
        let matching = sample_certificate();

        // A certificate describing the artifact exactly survives a re-save.
        let plain_path = dir.path().join("plain.kv");
        kv_io::save_kv_with_meta(&cache, &plain_path, "test-model", None, None)?;
        write_certificate(&plain_path, &matching)?;
        let saved = kv_io::save_kv_with_meta(&cache, &plain_path, "test-model", None, None)?;
        assert_eq!(saved.certificate, Some(matching.clone()));
        assert_eq!(read_certificate(&plain_path)?, Some(matching.clone()));

        // Each stale field is dropped instead of being carried forward.
        let stale_variants = [
            (
                "model",
                Certificate {
                    model_name: "other-model".to_string(),
                    ..matching.clone()
                },
            ),
            (
                "dtype",
                Certificate {
                    dtype: "BF16".to_string(),
                    ..matching.clone()
                },
            ),
            (
                "storage_dtype",
                Certificate {
                    storage_dtype: Some("BF16".to_string()),
                    ..matching.clone()
                },
            ),
            (
                "quantized",
                Certificate {
                    quantized: true,
                    ..matching.clone()
                },
            ),
            (
                "num_layers",
                Certificate {
                    kv_layout: KvLayout {
                        num_layers: 1,
                        ..matching.kv_layout
                    },
                    ..matching.clone()
                },
            ),
        ];
        for (name, stale) in stale_variants {
            let path = dir.path().join(format!("stale_{name}.kv"));
            kv_io::save_kv_with_meta(&cache, &path, "test-model", None, None)?;
            write_certificate(&path, &stale)?;
            let saved = kv_io::save_kv_with_meta(&cache, &path, "test-model", None, None)?;
            assert_eq!(saved.certificate, None, "stale {name} should be dropped");
            assert_eq!(read_certificate(&path)?, None);
        }

        // The quantized save path uses the quantized target dtype and stores
        // values as U8; a certificate describing that artifact is preserved.
        let quantized = kv_quant::quantize_kv(&cache)?;
        let quantized_path = dir.path().join("quantized.kv");
        kv_io::save_quantized_kv_with_meta(
            &quantized,
            &quantized_path,
            "test-model",
            QuantDtype::Float(DType::F16),
            None,
            None,
        )?;
        let matching_quantized = Certificate {
            quantized: true,
            storage_dtype: Some("U8".to_string()),
            ..matching.clone()
        };
        write_certificate(&quantized_path, &matching_quantized)?;
        let saved_q = kv_io::save_quantized_kv_with_meta(
            &quantized,
            &quantized_path,
            "test-model",
            QuantDtype::Float(DType::F16),
            None,
            None,
        )?;
        assert_eq!(saved_q.certificate, Some(matching_quantized.clone()));
        assert_eq!(read_certificate(&quantized_path)?, Some(matching_quantized));

        // A plain (non-quantized) certificate on a quantized artifact is stale.
        let stale_quantized_path = dir.path().join("stale_quantized.kv");
        kv_io::save_quantized_kv_with_meta(
            &quantized,
            &stale_quantized_path,
            "test-model",
            QuantDtype::Float(DType::F16),
            None,
            None,
        )?;
        write_certificate(&stale_quantized_path, &matching)?;
        let saved_q = kv_io::save_quantized_kv_with_meta(
            &quantized,
            &stale_quantized_path,
            "test-model",
            QuantDtype::Float(DType::F16),
            None,
            None,
        )?;
        assert_eq!(saved_q.certificate, None);
        assert_eq!(read_certificate(&stale_quantized_path)?, None);
        Ok(())
    }

    #[test]
    fn malformed_sidecar_blocks_resave() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("corrupt.kv");
        let cache = make_cache(1)?;
        kv_io::save_kv_with_meta(&cache, &path, "test-model", None, None)?;
        fs::write(KVArtifact::meta_path(&path), "{broken")?;

        assert!(kv_io::save_kv_with_meta(&cache, &path, "test-model", None, None).is_err());
        let quantized = kv_quant::quantize_kv(&cache)?;
        assert!(
            kv_io::save_quantized_kv_with_meta(
                &quantized,
                &path,
                "test-model",
                QuantDtype::Float(DType::F16),
                None,
                None,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn token_exact_verification_records_exact_token_comparison() {
        let passed = Verification::token_exact(16, true);
        assert_eq!(passed.method, "token_exact");
        assert!(passed.passed);
        assert_eq!(passed.tokens, 16);
        assert_eq!(passed.max_abs_logit_delta, 0.0);

        let failed = Verification::token_exact(16, false);
        assert_eq!(failed.method, "token_exact");
        assert!(!failed.passed);
        assert_eq!(failed.tokens, 16);
        assert_eq!(failed.max_abs_logit_delta, 0.0);
    }

    #[test]
    fn certificate_from_layers_derives_kv_layout() -> Result<()> {
        let cert = Certificate::from_layers(&make_cache(2)?, "test-model", "I8", Some("U8"), true)?;

        assert_eq!(cert.schema, CERTIFICATE_SCHEMA);
        assert_eq!(cert.model_name, "test-model");
        assert_eq!(
            cert.kv_layout,
            KvLayout {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 8,
            }
        );
        assert_eq!(cert.dtype, "I8");
        assert_eq!(cert.storage_dtype.as_deref(), Some("U8"));
        assert!(cert.quantized);
        assert_eq!(cert.rope, None);
        assert_eq!(cert.verification, None);
        assert_eq!(cert.provenance, None);
        Ok(())
    }

    #[test]
    fn certificate_from_layers_rejects_empty_cache() {
        let err =
            Certificate::from_layers(&Vec::new(), "test-model", "F16", None, false).unwrap_err();
        assert!(
            err.to_string().contains("no layers"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn certificate_from_cache_derives_kv_layout() -> Result<()> {
        let device = Device::Cpu;
        // The declared layout claims more layers than actually exist; the
        // certificate must report the real tensor count.
        let layout = CacheLayout {
            num_layers: 7,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F16,
        };
        let layers = (0..2)
            .map(|_| {
                Ok((
                    Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
                    Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
                ))
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let cache = Cache::new(layout, layers)?;

        // Caller-supplied dtype strings are kept verbatim for quantized
        // artifacts, whose tensor dtype is only the storage dtype.
        let cert = Certificate::from_cache(&cache, "test-model", "I8", Some("U8"), true);

        assert_eq!(cert.schema, CERTIFICATE_SCHEMA);
        assert_eq!(cert.model_name, "test-model");
        assert_eq!(
            cert.kv_layout,
            KvLayout {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 8,
            }
        );
        assert_eq!(cert.dtype, "I8");
        assert_eq!(cert.storage_dtype.as_deref(), Some("U8"));
        assert!(cert.quantized);
        assert_eq!(cert.rope, None);
        assert_eq!(cert.verification, None);
        assert_eq!(cert.provenance, None);
        Ok(())
    }
}
