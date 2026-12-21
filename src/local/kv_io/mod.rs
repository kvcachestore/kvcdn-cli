//! KV-cache serialization and metadata sidecar handling.
//!
//! Split into [`artifacts`] (types + sidecar read/write), [`save`] (write
//! paths) and [`load`] (read paths); everything is re-exported for callers.

mod artifacts;
mod load;
mod save;

pub use artifacts::{
    KVArtifact, QuantDtype, SidecarPrefixHashes, default_artifact_kind, parse_quant_dtype,
};

pub(crate) use artifacts::{read_meta, write_meta};
pub use load::{load_kv, read_kv_metadata};
pub use save::{
    save_kv, save_kv_with_meta, save_quantized_kv, save_quantized_kv_with_meta, save_raw_kv,
};

pub(crate) use save::{
    write_codec_payload_tensors, write_encoded_tensors, write_pro_quantized_tensors,
    write_quantized_tensors, write_raw_tensors,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::certificate::Certificate;
    use crate::models::KVCache;
    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};
    use std::collections::HashMap;

    fn make_cache(layers: usize, tokens: usize) -> KVCache {
        let dev = Device::Cpu;
        (0..layers)
            .map(|_| {
                let k = Tensor::zeros((1, 4, tokens, 16), DType::F16, &dev).unwrap();
                let v = Tensor::zeros((1, 4, tokens, 16), DType::F16, &dev).unwrap();
                (k, v)
            })
            .collect()
    }

    #[test]
    fn save_and_load_kv_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("artifact.safetensors");
        let cache = make_cache(3, 17);
        let saved = save_kv(&cache, &path, "test-model")?;
        assert_eq!(saved.num_layers, 3);
        assert_eq!(saved.num_tokens, 17);
        assert_eq!(saved.dtype, "F16");
        assert!(!saved.quantized);
        assert!(path.with_extension("safetensors.json").exists());

        let (loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(loaded.len(), 3);
        assert_eq!(artifact.model_name, "test-model");
        assert_eq!(artifact.num_layers, 3);
        assert_eq!(artifact.num_tokens, 17);
        assert_eq!(artifact.dtype, "F16");
        assert!(!artifact.quantized);

        let header_meta = read_kv_metadata(&path)?;
        assert_eq!(header_meta, artifact);
        Ok(())
    }

    #[test]
    fn save_and_load_quantized_kv_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q_artifact.safetensors");
        let cache = make_cache(2, 11);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let saved = save_quantized_kv(&quantized, &path, "q-model", QuantDtype::Float(DType::F16))?;
        assert_eq!(saved.num_layers, 2);
        assert_eq!(saved.num_tokens, 11);
        assert_eq!(saved.dtype, "F16");
        assert!(saved.quantized);

        let (loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(loaded.len(), 2);
        assert_eq!(artifact.model_name, "q-model");
        assert_eq!(artifact.dtype, "F16");
        assert!(artifact.quantized);

        let header_meta = read_kv_metadata(&path)?;
        assert_eq!(header_meta, artifact);
        Ok(())
    }

    #[test]
    fn read_kv_metadata_header_fallback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy.safetensors");
        let cache = make_cache(4, 23);
        candle_core::safetensors::save(
            &cache
                .iter()
                .enumerate()
                .flat_map(|(i, (k, v))| {
                    [(format!("k_{i}"), k.clone()), (format!("v_{i}"), v.clone())]
                })
                .collect::<HashMap<String, Tensor>>(),
            &path,
        )?;

        let meta = read_kv_metadata(&path)?;
        assert_eq!(meta.num_layers, 4);
        assert_eq!(meta.num_tokens, 23);
        assert_eq!(meta.dtype, "F16");
        assert!(!meta.quantized);
        Ok(())
    }

    #[test]
    fn read_kv_metadata_quantized_header_fallback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy_q.safetensors");
        let cache = make_cache(2, 7);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let tensors: HashMap<String, Tensor> = quantized
            .iter()
            .enumerate()
            .flat_map(|(i, (k_s, k_q, v_s, v_q))| {
                [
                    (format!("k_{i}_q"), k_q.clone()),
                    (format!("k_{i}_s"), k_s.clone()),
                    (format!("v_{i}_q"), v_q.clone()),
                    (format!("v_{i}_s"), v_s.clone()),
                ]
            })
            .collect();
        candle_core::safetensors::save(&tensors, &path)?;

        let meta = read_kv_metadata(&path)?;
        assert_eq!(meta.num_layers, 2);
        assert_eq!(meta.num_tokens, 7);
        assert!(meta.quantized);
        // Without a sidecar the header only knows the quantized storage dtype.
        assert_eq!(meta.dtype, "U8");
        Ok(())
    }

    #[test]
    fn parse_quant_dtype_accepts_float_targets() {
        assert_eq!(
            parse_quant_dtype("F16").unwrap(),
            QuantDtype::Float(DType::F16)
        );
        assert_eq!(
            parse_quant_dtype("F32").unwrap(),
            QuantDtype::Float(DType::F32)
        );
        assert_eq!(
            parse_quant_dtype("BF16").unwrap(),
            QuantDtype::Float(DType::BF16)
        );
        assert_eq!(
            parse_quant_dtype("FP8").unwrap(),
            QuantDtype::Float(DType::F8E4M3)
        );
        assert_eq!(
            parse_quant_dtype("F8").unwrap(),
            QuantDtype::Float(DType::F8E4M3)
        );
        assert_eq!(
            parse_quant_dtype("F8E4M3").unwrap(),
            QuantDtype::Float(DType::F8E4M3)
        );
    }

    #[test]
    fn parse_quant_dtype_rejects_unsupported_targets() {
        for unsupported in ["U8", "I4", "U4", "FP4", "F4", "FP1"] {
            let err = parse_quant_dtype(unsupported).unwrap_err().to_string();
            assert!(
                err.contains("not supported"),
                "expected unsupported error for {unsupported}, got: {err}"
            );
        }
    }

    #[test]
    fn parse_dtype_accepts_i8_storage() {
        assert_eq!(parse_quant_dtype("I8").unwrap(), QuantDtype::Int8);
    }

    #[test]
    fn save_and_load_int8_quantized_kv() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q_i8.safetensors");
        let cache = make_cache(2, 11);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let saved = save_quantized_kv(&quantized, &path, "q-model", QuantDtype::Int8)?;
        assert_eq!(saved.dtype, "I8");
        assert_eq!(saved.storage_dtype.as_deref(), Some("U8"));
        assert!(saved.quantized);

        let (loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(loaded.len(), 2);
        assert_eq!(artifact.dtype, "I8");
        assert_eq!(artifact.storage_dtype.as_deref(), Some("U8"));
        assert!(artifact.quantized);
        Ok(())
    }

    #[test]
    fn legacy_sidecar_defaults_to_ordinary_artifact_kind() -> Result<()> {
        let legacy = r#"{
            "model_name": "legacy-model",
            "num_layers": 1,
            "num_tokens": 4,
            "dtype": "F16",
            "storage_dtype": "F16",
            "nbytes": 100,
            "quantized": false
        }"#;
        let artifact: KVArtifact = serde_json::from_str(legacy)?;
        assert_eq!(artifact.artifact_kind, "artifact");
        assert_eq!(artifact.base_digest, None);
        Ok(())
    }

    #[test]
    fn save_raw_kv_writes_supplied_metadata_and_refuses_certified_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("raw.kv");
        let cache = make_cache(2, 5);
        let mut artifact = save_kv(&cache, &path, "test-model")?;
        artifact.model_name = "supplied-model".to_string();
        artifact.artifact_kind = "delta".to_string();

        save_raw_kv(&cache, &path, &artifact)?;
        assert_eq!(read_meta(&path)?, Some(artifact.clone()));

        let cert = Certificate::from_layers(&cache, "test-model", "F16", Some("F16"), false)?;
        crate::local::certificate::write_certificate(&path, &cert)?;
        let err = save_raw_kv(&cache, &path, &artifact)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("certificate"),
            "certified paths must be protected, got: {err}"
        );

        let err = save_raw_kv(&Vec::new(), dir.path().join("empty.kv"), &artifact)
            .unwrap_err()
            .to_string();
        assert!(err.contains("empty"), "unexpected error: {err}");
        Ok(())
    }

    #[test]
    fn resave_updates_prompt_marker_on_preserved_certificate() -> Result<()> {
        use crate::local::certificate::{
            CERTIFICATE_SCHEMA, KvLayout, Provenance, Verification, write_certificate,
        };

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("marker.kv");
        let cache = make_cache(1, 3);
        let cert = Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: 1,
                num_kv_heads: 4,
                head_dim: 16,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            storage_codec: None,
            verification: Some(Verification::token_exact(3, true)),
            provenance: Some(Provenance {
                source: None,
                license: None,
                transform_chain: vec!["verify".to_string()],
                prompt_stored: true,
                scrubbed: true,
            }),
        };
        save_kv(&cache, &path, "test-model")?;
        write_certificate(&path, &cert)?;

        let with_text = save_kv_with_meta(
            &cache,
            &path,
            "test-model",
            Some("prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        let provenance = with_text
            .certificate
            .as_ref()
            .and_then(|c| c.provenance.as_ref())
            .expect("preserved provenance");
        assert!(provenance.prompt_stored);
        assert!(!provenance.scrubbed, "storing text reopens the scrub flag");

        let without_text = save_kv_with_meta(&cache, &path, "test-model", None, None)?;
        let provenance = without_text
            .certificate
            .as_ref()
            .and_then(|c| c.provenance.as_ref())
            .expect("preserved provenance");
        assert!(!provenance.prompt_stored);
        Ok(())
    }

    #[test]
    fn resave_with_prompt_creates_provenance_on_legacy_certificate() -> Result<()> {
        use crate::local::certificate::{CERTIFICATE_SCHEMA, KvLayout, write_certificate};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy_cert.kv");
        let cache = make_cache(1, 3);
        let legacy = Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: 1,
                num_kv_heads: 4,
                head_dim: 16,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            storage_codec: None,
            verification: Some(crate::local::certificate::Verification::token_exact(
                3, true,
            )),
            provenance: None,
        };
        save_kv(&cache, &path, "test-model")?;
        write_certificate(&path, &legacy)?;

        let saved = save_kv_with_meta(
            &cache,
            &path,
            "test-model",
            Some("prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        let provenance = saved
            .certificate
            .as_ref()
            .and_then(|cert| cert.provenance.as_ref())
            .expect("provenance created for stored prompt");
        assert!(provenance.prompt_stored);
        assert!(!provenance.scrubbed);
        assert!(provenance.transform_chain.is_empty());
        Ok(())
    }

    #[test]
    fn save_raw_kv_fails_closed_on_prompt_data_without_matching_marker() -> Result<()> {
        use crate::local::certificate::Provenance;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("raw.kv");
        let cache = make_cache(1, 3);
        save_kv(&cache, &path, "test-model")?;
        let mut artifact = read_meta(&path)?.expect("sidecar");
        artifact.prompt = Some("stored prompt".to_string());
        artifact.tokens = Some(vec![1, 2, 3]);
        artifact.certificate = Some(Certificate::from_layers(
            &cache,
            "test-model",
            "F16",
            Some("F16"),
            false,
        )?);

        let err = save_raw_kv(&cache, &path, &artifact)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("provenance marker"),
            "expected marker error, got: {err}"
        );

        let mut cert = artifact.certificate.clone().expect("certificate");
        cert.provenance = Some(Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored: true,
            scrubbed: false,
        });
        artifact.certificate = Some(cert);
        save_raw_kv(&cache, &path, &artifact)?;
        assert_eq!(read_meta(&path)?, Some(artifact));
        Ok(())
    }

    #[test]
    fn save_and_load_kv_with_prompt_and_tokens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("artifact.kv");
        let cache = make_cache(2, 5);
        let prompt = "hello world".to_string();
        let tokens = vec![1u32, 2, 3, 4, 5];
        let saved = save_kv_with_meta(
            &cache,
            &path,
            "test-model",
            Some(prompt.clone()),
            Some(tokens.clone()),
        )?;
        assert_eq!(saved.prompt, Some(prompt));
        assert_eq!(saved.tokens, Some(tokens));

        let (_loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(artifact.prompt, Some("hello world".to_string()));
        assert_eq!(artifact.tokens, Some(vec![1, 2, 3, 4, 5]));
        Ok(())
    }
}
