use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};

use crate::cli::MapArgs;
use crate::local::certificate::{Certificate, Provenance, RopeCertificate, write_certificate};
use crate::local::kv_io;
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

fn rope_config_from_certificate(rope: &RopeCertificate) -> Result<RopeConfig> {
    let rope_scaling = match rope.rope_scaling.as_ref() {
        Some(value) => Some(
            serde_json::from_value::<RopeScaling>(value.clone())
                .context("invalid rope_scaling in source certificate")?,
        ),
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
) -> Result<Certificate> {
    let mut certificate = Certificate::from_layers(cache, target_id, "F16", Some("F16"), false)?;
    certificate.rope = Some(rope_certificate(target_rope));
    certificate.provenance = Some(Provenance {
        source: None,
        license: None,
        transform_chain: vec![format!("map:{source_id}->{target_id}")],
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

    let device = Device::Cpu;
    let (layers, artifact) = kv_io::load_kv(&args.input, &device)?;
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

    let source_rope = match artifact.certificate.as_ref().and_then(|c| c.rope.as_ref()) {
        Some(rope) => rope_config_from_certificate(rope)?,
        None => {
            let revision = engine::resolve_revision(None);
            let bundle = engine::load_model(&source_id, &revision, DType::F16)?;
            bundle.model.rope_config().context(
                "source artifact has no RoPE certificate and source model exposes no RoPE config; refusing to produce an unrotated cache",
            )?
        }
    };

    let revision = engine::resolve_revision(None);
    let target_bundle = engine::load_model(&target_id, &revision, DType::F16)?;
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
    kv_io::save_kv_with_meta(
        &mapped_layers,
        &args.output,
        &target_id,
        None,
        artifact.tokens.clone(),
    )?;
    let certificate = mapped_certificate(&mapped_layers, &source_id, &target_id, &target_rope)?;
    write_certificate(&args.output, &certificate)?;

    eprintln!(
        "Wrote experimental mapped artifact to {}. It is UNVERIFIED; run `kvcdn verify` to obtain token_exact evidence before use.",
        args.output
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::*;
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
        let certificate =
            mapped_certificate(&sample_cache(), "source-model", "target-model", &config).unwrap();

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
}
