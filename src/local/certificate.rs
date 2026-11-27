use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::local::kv_io::KVArtifact;
use crate::models::Cache;

/// Version of the compatibility certificate schema written by this build.
pub const CERTIFICATE_SCHEMA: u8 = 1;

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Provenance {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub transform_chain: Vec<String>,
    #[serde(default)]
    pub scrubbed: bool,
}

impl Certificate {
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
                num_layers: cache.layout.num_layers,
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
/// Existing sidecar metadata is preserved. If no sidecar exists yet, a minimal
/// one is created so the certificate can be attached before the full artifact
/// metadata is written.
pub fn write_certificate<P: AsRef<Path>>(path: P, certificate: &Certificate) -> Result<()> {
    let meta_path = KVArtifact::meta_path(path);
    let mut artifact: KVArtifact = if meta_path.exists() {
        let text = fs::read_to_string(&meta_path)
            .with_context(|| format!("reading {}", meta_path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", meta_path.display()))?
    } else {
        KVArtifact {
            model_name: certificate.model_name.clone(),
            num_layers: certificate.kv_layout.num_layers,
            num_tokens: 0,
            dtype: certificate.dtype.clone(),
            storage_dtype: certificate.storage_dtype.clone(),
            nbytes: 0,
            quantized: certificate.quantized,
            prompt: None,
            tokens: None,
            certificate: None,
        }
    };
    artifact.certificate = Some(certificate.clone());
    let bytes = serde_json::to_vec_pretty(&artifact)?;
    fs::write(&meta_path, bytes).with_context(|| format!("writing {}", meta_path.display()))?;
    Ok(())
}

/// Read the compatibility certificate from the JSON sidecar at `path`.
/// Returns `None` for artifacts without a sidecar or without a certificate.
pub fn read_certificate<P: AsRef<Path>>(path: P) -> Result<Option<Certificate>> {
    let meta_path = KVArtifact::meta_path(path);
    if !meta_path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&meta_path)
        .with_context(|| format!("reading {}", meta_path.display()))?;
    let artifact: KVArtifact =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", meta_path.display()))?;
    Ok(artifact.certificate)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};

    use super::{
        Certificate, KvLayout, Provenance, RopeCertificate, Verification, read_certificate,
        write_certificate,
    };
    use crate::local::kv_io::{self, KVArtifact, QuantDtype};
    use crate::local::kv_quant;
    use crate::models::{Cache, CacheLayout};

    fn sample_certificate() -> Certificate {
        Certificate {
            schema: 1,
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
                scrubbed: true,
            }),
        }
    }

    #[test]
    fn certificate_round_trips_through_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("artifact.kv");
        let cert = sample_certificate();

        write_certificate(&path, &cert)?;

        assert_eq!(read_certificate(&path)?, Some(cert.clone()));

        let meta_path = dir.path().join("artifact.kv.json");
        let artifact: KVArtifact = serde_json::from_str(&fs::read_to_string(meta_path)?)?;
        assert_eq!(artifact.certificate, Some(cert));
        Ok(())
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
    fn save_paths_preserve_existing_certificate() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let device = Device::Cpu;
        let cache = vec![(
            Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
            Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
        )];
        let cert = sample_certificate();

        let plain_path = dir.path().join("plain.kv");
        write_certificate(&plain_path, &cert)?;
        let saved = kv_io::save_kv_with_meta(&cache, &plain_path, "test-model", None, None)?;
        assert_eq!(saved.certificate, Some(cert.clone()));
        assert_eq!(read_certificate(&plain_path)?, Some(cert.clone()));

        let quantized_path = dir.path().join("quantized.kv");
        write_certificate(&quantized_path, &cert)?;
        let quantized = kv_quant::quantize_kv(&cache)?;
        let saved_q = kv_io::save_quantized_kv_with_meta(
            &quantized,
            &quantized_path,
            "test-model",
            QuantDtype::Float(DType::F16),
            None,
            None,
        )?;
        assert_eq!(saved_q.certificate, Some(cert.clone()));
        assert_eq!(read_certificate(&quantized_path)?, Some(cert));
        Ok(())
    }

    #[test]
    fn certificate_from_cache_derives_kv_layout() -> Result<()> {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F16,
        };
        let layers = (0..layout.num_layers)
            .map(|_| {
                Ok((
                    Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
                    Tensor::zeros((1, 4, 3, 8), DType::F16, &device)?,
                ))
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let cache = Cache::new(layout, layers)?;

        let cert = Certificate::from_cache(&cache, "test-model", "F16", Some("F16"), false);

        assert_eq!(cert.schema, 1);
        assert_eq!(cert.model_name, "test-model");
        assert_eq!(
            cert.kv_layout,
            KvLayout {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 8,
            }
        );
        assert_eq!(cert.dtype, "F16");
        assert_eq!(cert.storage_dtype.as_deref(), Some("F16"));
        assert!(!cert.quantized);
        assert_eq!(cert.rope, None);
        assert_eq!(cert.verification, None);
        assert_eq!(cert.provenance, None);
        Ok(())
    }
}
