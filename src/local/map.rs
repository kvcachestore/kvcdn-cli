use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};

use crate::cli::MapArgs;
use crate::local::certificate::{
    self, Certificate, Provenance, RopeCertificate, write_certificate,
};
use crate::local::kv_io::{self, KVArtifact};
use crate::local::markers;
use crate::models::engine;
use crate::models::mapper::{MapperRegistry, SameFamilyRoPEMapper};
use crate::models::rope::{RopeConfig, RopeScaling};
use crate::models::{Cache, CacheLayout, KVCache};

/// Source KV artifacts must already be unquantized floats for RoPE math to be
/// meaningful; quantized artifacts cannot be mapped without dequantization
/// metadata that this experimental path intentionally does not invent.
fn source_dtype(dtype: &str) -> Result<DType> {
    match dtype {
        "F16" => Ok(DType::F16),
        "F32" => Ok(DType::F32),
        other => bail!(
            "unsupported source KV dtype {other}: experimental map accepts F16 and F32 artifacts only"
        ),
    }
}

/// Fail closed on sources whose RoPE math cannot be trusted: dequantized
/// tensors look like plain floats once loaded, so the sidecar flag is the only
/// reliable signal that the source was quantized.
fn validate_source_artifact(artifact: &KVArtifact) -> Result<()> {
    if artifact.quantized {
        bail!(
            "source artifact is quantized (dtype {}); experimental map requires an unquantized F16 or F32 source; produce an unquantized source artifact and retry",
            artifact.dtype
        );
    }
    source_dtype(&artifact.dtype)?;
    Ok(())
}

/// Read the source RoPE config through `read_certificate` so schema and
/// sidecar validation are applied before the config is trusted.
fn source_rope_from_certificate(path: &Path) -> Result<Option<RopeConfig>> {
    let Some(certificate) = certificate::read_certificate(path)? else {
        return Ok(None);
    };
    certificate
        .rope
        .as_ref()
        .map(rope_config_from_certificate)
        .transpose()
}

/// Reject unsupported `rope_type` aliases anywhere in a scaling object,
/// including case variants and nested objects/arrays. Only `llama3` has the
/// semantics this mapper implements; absence is legacy Llama3-style scaling.
fn validate_rope_types(value: &serde_json::Value) -> Result<()> {
    match value {
        serde_json::Value::Object(fields) => {
            for (key, child) in fields {
                let normalized = key.to_ascii_lowercase();
                if normalized == "rope_type" || normalized == "ropetype" {
                    match child.as_str() {
                        Some("llama3") => {}
                        Some(other) => bail!(
                            "unsupported rope_type {other:?} in source certificate; supported types: llama3 (scaling without rope_type is treated as legacy llama3)"
                        ),
                        None => bail!(
                            "invalid rope_type in source certificate: expected a string; supported types: llama3"
                        ),
                    }
                }
                validate_rope_types(child)?;
            }
            Ok(())
        }
        serde_json::Value::Array(items) => {
            for item in items {
                validate_rope_types(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn rope_config_from_certificate(rope: &RopeCertificate) -> Result<RopeConfig> {
    let rope_scaling = match rope.rope_scaling.as_ref() {
        Some(value) => {
            validate_rope_types(value)?;
            Some(
                serde_json::from_value::<RopeScaling>(value.clone())
                    .context("invalid rope_scaling in source certificate")?,
            )
        }
        None => None,
    };
    Ok(RopeConfig {
        head_dim: rope.head_dim,
        rope_theta: rope.rope_theta,
        rope_scaling,
    })
}

fn rope_certificate(config: &RopeConfig) -> RopeCertificate {
    let rope_scaling = config.rope_scaling.map(|scaling| {
        serde_json::json!({
            "rope_type": "llama3",
            "factor": scaling.factor,
            "low_freq_factor": scaling.low_freq_factor,
            "high_freq_factor": scaling.high_freq_factor,
            "original_max_position_embeddings": scaling.original_max_position_embeddings,
        })
    });
    RopeCertificate {
        head_dim: config.head_dim,
        rope_theta: config.rope_theta,
        rope_scaling,
    }
}

fn mapped_certificate(
    cache: &KVCache,
    source_id: &str,
    target_id: &str,
    target_rope: &RopeConfig,
    tokens: &[u32],
) -> Result<Certificate> {
    let mut certificate = Certificate::from_layers(cache, target_id, "F16", Some("F16"), false)?;
    certificate.rope = Some(rope_certificate(target_rope));
    certificate.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec![format!("map:{source_id}->{target_id}")],
        // Mapped artifacts carry source token IDs for prefix lookups but no
        // prompt text, so the marker follows the tokens actually stored.
        prompt_stored: markers::from_options(None, Some(tokens), None).prompt_stored,
        scrubbed: false,
    });
    // No logits or continuations were measured by this transform, so no
    // verification claim may be recorded.
    certificate.verification = None;
    Ok(certificate)
}

pub fn run(args: MapArgs) -> Result<()> {
    if !args.experimental {
        bail!("KV mapping is experimental: pass --experimental to proceed");
    }
    eprintln!(
        "WARNING: KV mapping is EXPERIMENTAL. Cross-model compatibility is unproven; \
         cross-model transfer is not a shipped capability. This output is unverified \
         until `kvcdn verify` succeeds."
    );

    certificate::ensure_output_is_not_certified(Path::new(&args.output))?;

    let device = Device::Cpu;
    let (layers, artifact) = kv_io::load_kv(&args.input, &device)?;
    validate_source_artifact(&artifact)?;
    let (first_k, _) = layers.first().context("source KV artifact has no layers")?;
    let (_, num_kv_heads, num_tokens, head_dim) = first_k.dims4()?;
    let dtype = source_dtype(&artifact.dtype)?;
    let source_layout = CacheLayout {
        num_layers: layers.len(),
        num_kv_heads,
        head_dim,
        dtype,
    };
    let source_cache = Cache::new(source_layout, layers)?;

    let source_id = artifact.model_name.clone();
    let target_id = args.target_model.clone();

    let source_rope = match source_rope_from_certificate(Path::new(&args.input))? {
        Some(rope) => rope,
        None => {
            let revision = engine::resolve_revision(None);
            let bundle = engine::load_model(&source_id, &revision, DType::F16)
                .with_context(|| format!("loading source model {source_id}"))?;
            bundle.model.rope_config().context(
                "source artifact has no RoPE certificate and source model exposes no RoPE config; refusing to produce an unrotated cache",
            )?
        }
    };

    let revision = engine::resolve_revision(None);
    let target_bundle = engine::load_model(&target_id, &revision, DType::F16)
        .with_context(|| format!("loading target model {target_id}"))?;
    let target_layout = target_bundle.model.config().cache_layout(DType::F16);
    let target_rope = target_bundle
        .model
        .rope_config()
        .context("target model exposes no RoPE config; refusing to produce an unrotated cache")?;

    let mapper = SameFamilyRoPEMapper::new(
        source_layout,
        target_layout,
        source_rope,
        target_rope,
        &source_id,
        &target_id,
    );
    let mut registry = MapperRegistry::new();
    registry.register(Box::new(mapper));
    let mapper = registry
        .get(&source_id, &target_id)
        .context("registered same-family mapper could not be resolved")?;

    let positions = Tensor::arange(0u32, num_tokens as u32, &device)?;
    let mapped = mapper.map(&source_cache, &positions)?;
    let mapped_layers = mapped.layers.clone();

    // Never duplicate raw source prompt text into a derived artifact; carry
    // token IDs so prefix hashes for lookups still work.
    let tokens = artifact.tokens.clone().unwrap_or_default();
    kv_io::save_kv_with_meta(
        &mapped_layers,
        &args.output,
        &target_id,
        None,
        artifact.tokens.clone(),
    )?;
    let certificate = mapped_certificate(
        &mapped_layers,
        &source_id,
        &target_id,
        &target_rope,
        &tokens,
    )?;
    write_certificate(&args.output, &certificate).with_context(|| {
        format!(
            "artifact was saved successfully at {} but its certificate could not be written",
            args.output
        )
    })?;

    eprintln!(
        "Wrote experimental mapped artifact to {}. It is UNVERIFIED; run `kvcdn verify` to obtain token_exact evidence before use.",
        args.output
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use candle_core::{DType, Device, Tensor};
    use serde_json::json;

    use super::*;
    use crate::local::kv_io::KVArtifact;
    use crate::models::{RopeConfig, RopeScaling};

    fn rope_config() -> RopeConfig {
        RopeConfig {
            head_dim: 8,
            rope_theta: 10_000.0,
            rope_scaling: Some(RopeScaling {
                factor: 4.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            }),
        }
    }

    fn sample_cache() -> KVCache {
        let device = Device::Cpu;
        (0..2)
            .map(|_| {
                Ok((
                    Tensor::zeros((1, 2, 3, 8), DType::F16, &device)?,
                    Tensor::zeros((1, 2, 3, 8), DType::F16, &device)?,
                ))
            })
            .collect::<candle_core::Result<_>>()
            .unwrap()
    }

    #[test]
    fn rope_certificate_round_trips_rope_config() {
        let config = rope_config();
        let certificate = rope_certificate(&config);
        let parsed = rope_config_from_certificate(&certificate).unwrap();
        assert_eq!(parsed, config);
    }

    #[test]
    fn mapped_certificate_records_derivation_without_verification() {
        let config = rope_config();
        let certificate = mapped_certificate(
            &sample_cache(),
            "source-model",
            "target-model",
            &config,
            &[1, 2, 3],
        )
        .unwrap();

        assert_eq!(certificate.model_name, "target-model");
        assert_eq!(certificate.rope, Some(rope_certificate(&config)));
        assert_eq!(certificate.verification, None);
        let provenance = certificate.provenance.as_ref().unwrap();
        assert_eq!(provenance.source, None);
        assert_eq!(provenance.license, None);
        assert_eq!(
            provenance.transform_chain,
            vec!["map:source-model->target-model".to_string()]
        );
        assert!(!provenance.scrubbed);
        assert!(
            provenance.prompt_stored,
            "mapped artifacts carry source token IDs"
        );

        let empty_tokens = mapped_certificate(
            &sample_cache(),
            "source-model",
            "target-model",
            &config,
            &[],
        )
        .unwrap();
        assert!(
            empty_tokens.provenance.as_ref().unwrap().prompt_stored,
            "an empty token vector is still stored prompt data; presence wins"
        );
    }

    #[test]
    fn source_dtype_accepts_only_unquantized_float_dtypes() {
        assert_eq!(source_dtype("F16").unwrap(), DType::F16);
        assert_eq!(source_dtype("F32").unwrap(), DType::F32);
        for unsupported in ["BF16", "I8", "FP8", "mystery"] {
            let err = source_dtype(unsupported).unwrap_err();
            assert!(
                err.to_string().contains("unsupported"),
                "unexpected error: {err}"
            );
        }
    }

    fn source_artifact(dtype: &str, quantized: bool) -> KVArtifact {
        KVArtifact {
            phase: None,
            prefix_hashes: None,
            model_name: "source-model".to_string(),
            num_layers: 2,
            num_tokens: 3,
            dtype: dtype.to_string(),
            storage_dtype: Some(dtype.to_string()),
            nbytes: 1,
            quantized,
            prompt: None,
            tokens: None,
            certificate: None,
            base_digest: None,
            artifact_kind: crate::local::kv_io::default_artifact_kind(),
        }
    }

    #[test]
    fn validate_source_artifact_rejects_quantized_sources() {
        let err = validate_source_artifact(&source_artifact("F16", true)).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("quantized"), "unexpected error: {message}");
        assert!(
            message.contains("unquantized"),
            "error does not direct user to unquantized source: {message}"
        );
    }

    #[test]
    fn validate_source_artifact_accepts_unquantized_float_sources() {
        for dtype in ["F16", "F32"] {
            assert!(validate_source_artifact(&source_artifact(dtype, false)).is_ok());
        }
        for dtype in ["BF16", "I8", "FP8", "mystery"] {
            let err = validate_source_artifact(&source_artifact(dtype, false)).unwrap_err();
            assert!(
                err.to_string().contains("unsupported"),
                "unexpected error for {dtype}: {err}"
            );
        }
    }

    fn llama3_scaling(rope_type: Option<&str>) -> serde_json::Value {
        let mut scaling = json!({
            "factor": 4.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        });
        if let Some(rope_type) = rope_type {
            scaling["rope_type"] = json!(rope_type);
        }
        scaling
    }

    fn rope_certificate_with_scaling(scaling: serde_json::Value) -> RopeCertificate {
        RopeCertificate {
            head_dim: 8,
            rope_theta: 10_000.0,
            rope_scaling: Some(scaling),
        }
    }

    #[test]
    fn rope_config_rejects_unsupported_rope_types() {
        for rope_type in ["default", "dynamic", "linear", "experimental-scaling"] {
            let cert = rope_certificate_with_scaling(llama3_scaling(Some(rope_type)));
            let err = rope_config_from_certificate(&cert).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("unsupported rope_type"),
                "unexpected error: {message}"
            );
            assert!(
                message.contains(rope_type),
                "error does not name rejected type {rope_type}: {message}"
            );
            assert!(
                message.contains("llama3"),
                "error does not list supported types: {message}"
            );
        }
    }

    #[test]
    fn rope_config_accepts_llama3_and_legacy_scaling() {
        for scaling in [llama3_scaling(Some("llama3")), llama3_scaling(None)] {
            let cert = rope_certificate_with_scaling(scaling);
            assert_eq!(rope_config_from_certificate(&cert).unwrap(), rope_config());
        }
    }

    #[test]
    fn rope_config_rejects_case_variant_rope_type_key() {
        let mut scaling = llama3_scaling(None);
        scaling["RopeType"] = json!("default");
        let cert = rope_certificate_with_scaling(scaling);
        let err = rope_config_from_certificate(&cert).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported rope_type"),
            "unexpected error: {message}"
        );
        assert!(message.contains("default"), "error misses type: {message}");
    }

    #[test]
    fn rope_config_rejects_nested_rope_type_key() {
        let mut scaling = llama3_scaling(None);
        scaling["meta"] = json!({"rope_type": "dynamic"});
        let cert = rope_certificate_with_scaling(scaling);
        let err = rope_config_from_certificate(&cert).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported rope_type"),
            "unexpected error: {message}"
        );
        assert!(message.contains("dynamic"), "error misses type: {message}");
    }

    #[test]
    fn rope_config_accepts_nested_llama3_and_absent_rope_type_keys() {
        let mut nested = llama3_scaling(None);
        nested["meta"] = json!({"rope_type": "llama3", "note": "still llama3"});
        nested["items"] = json!([{"rope_type": "llama3"}]);
        assert_eq!(
            rope_config_from_certificate(&rope_certificate_with_scaling(nested)).unwrap(),
            rope_config()
        );

        let mut absent = llama3_scaling(None);
        absent["items"] = json!([{"factor": 4.0}]);
        assert_eq!(
            rope_config_from_certificate(&rope_certificate_with_scaling(absent)).unwrap(),
            rope_config()
        );
    }

    #[test]
    fn rope_config_rejects_malformed_scaling_fields() {
        let mut scaling = llama3_scaling(Some("llama3"));
        scaling["factor"] = json!("four");
        let cert = rope_certificate_with_scaling(scaling);
        let err = rope_config_from_certificate(&cert).unwrap_err();
        assert!(
            err.to_string().contains("invalid rope_scaling"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rope_certificate_marks_scaling_as_llama3() {
        let cert = rope_certificate(&rope_config());
        let scaling = cert
            .rope_scaling
            .as_ref()
            .expect("scaling should be emitted");
        assert_eq!(scaling["rope_type"], json!("llama3"));
        assert_eq!(rope_config_from_certificate(&cert).unwrap(), rope_config());
    }

    #[test]
    fn ensure_output_is_not_certified_refuses_certified_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("mapped.kv");
        let cache = sample_cache();
        kv_io::save_kv_with_meta(&cache, &output, "source-model", None, None)?;
        let mut cert =
            mapped_certificate(&cache, "source-model", "target-model", &rope_config(), &[])?;
        cert.verification = Some(certificate::Verification::token_exact(16, true));
        certificate::write_certificate(&output, &cert)?;

        let err = certificate::ensure_output_is_not_certified(&output).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("already certified"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("new output path"),
            "error does not suggest a new path: {message}"
        );
        Ok(())
    }

    #[test]
    fn ensure_output_is_not_certified_allows_uncertified_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("mapped.kv");
        certificate::ensure_output_is_not_certified(&output)?;
        kv_io::save_kv_with_meta(&sample_cache(), &output, "source-model", None, None)?;
        certificate::ensure_output_is_not_certified(&output)?;
        Ok(())
    }

    #[test]
    fn source_rope_from_certificate_enforces_certificate_schema() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.kv");
        let cache = sample_cache();
        kv_io::save_kv_with_meta(&cache, &input, "source-model", None, None)?;
        let cert = mapped_certificate(&cache, "source-model", "target-model", &rope_config(), &[])?;
        certificate::write_certificate(&input, &cert)?;
        assert_eq!(source_rope_from_certificate(&input)?, Some(rope_config()));

        let meta_path = KVArtifact::meta_path(&input);
        let mut artifact: KVArtifact = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        let mut invalid = cert;
        invalid.schema = 0;
        artifact.certificate = Some(invalid);
        fs::write(&meta_path, serde_json::to_vec_pretty(&artifact)?)?;

        let err = source_rope_from_certificate(&input).unwrap_err();
        assert!(
            err.to_string().contains("unsupported certificate schema"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
