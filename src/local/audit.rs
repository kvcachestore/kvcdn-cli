//! Sidecar-only prompt audit and scrubbing.
//!
//! This module never inspects KV tensor contents: it reports and removes the
//! prompt text/token IDs recorded in an artifact's JSON sidecar. Information
//! encoded in the tensors themselves is out of scope.

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use serde::Serialize;

use crate::cli::{AuditArgs, ScrubArgs};
use crate::local::certificate::{
    Certificate, Provenance, ensure_output_is_not_certified, write_certificate,
};
use crate::local::kv_io::{self, KVArtifact, SidecarPrefixHashes};
use crate::local::markers;
use crate::local::transform_write::same_inode;

pub const FINDING_SIDECAR_PROMPT_TEXT: &str = "sidecar_prompt_text";
pub const FINDING_SIDECAR_TOKEN_IDS: &str = "sidecar_token_ids";
pub const FINDING_UNSCRUBBED_MARKER: &str = "unscrubbed_prompt_marker";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Finding {
    pub code: String,
    pub severity: String,
    pub message: String,
}

fn finding(code: &str, message: &str) -> Finding {
    Finding {
        code: code.to_string(),
        severity: "warning".to_string(),
        message: message.to_string(),
    }
}

/// Pure, sidecar-only audit. No tensor data is read or written here.
pub fn findings(artifact: &KVArtifact) -> Vec<Finding> {
    let marker = artifact
        .certificate
        .as_ref()
        .and_then(|certificate| certificate.provenance.as_ref());
    let stored_now = markers::from_artifact(artifact, None).prompt_stored;
    let mut found = Vec::new();

    if artifact.prompt.is_some() {
        found.push(finding(
            FINDING_SIDECAR_PROMPT_TEXT,
            "sidecar stores original prompt text; `kvcdn scrub` removes it from a new artifact (KV tensors are unchanged)",
        ));
    }
    if artifact.tokens.is_some() {
        found.push(finding(
            FINDING_SIDECAR_TOKEN_IDS,
            "sidecar stores prompt token IDs; `kvcdn scrub` removes them from a new artifact (KV tensors are unchanged)",
        ));
    }
    if let Some(provenance) = marker {
        if provenance.prompt_stored && !provenance.scrubbed {
            found.push(finding(
                FINDING_UNSCRUBBED_MARKER,
                "certificate provenance records prompt_stored=true without scrubbed=true",
            ));
        } else if provenance.scrubbed && stored_now {
            found.push(finding(
                FINDING_UNSCRUBBED_MARKER,
                "certificate provenance scrubbed=true conflicts with prompt text/token IDs still stored in the sidecar",
            ));
        }
    }
    found
}

/// Inspect an artifact's sidecar and print a JSON report to stdout. Read-only.
pub fn run(args: AuditArgs) -> Result<()> {
    let artifact = kv_io::read_kv_metadata(&args.input)
        .with_context(|| format!("reading artifact metadata from {}", args.input))?;
    let report = serde_json::json!({
        "artifact": args.input,
        "findings": findings(&artifact),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Sidecar scrubbing: writes a new artifact, leaving the source untouched.
pub mod scrub {
    use super::*;

    pub fn run(args: ScrubArgs) -> Result<()> {
        let input = Path::new(&args.input);
        let output = Path::new(&args.output);
        let same_file = input == output
            || (input.exists()
                && output.exists()
                && std::fs::canonicalize(input)? == std::fs::canonicalize(output)?)
            || same_inode(input, output)?
            || same_inode(
                &KVArtifact::meta_path(input),
                &KVArtifact::meta_path(output),
            )?;
        if same_file {
            bail!("scrub input and output must be different paths");
        }
        ensure_output_is_not_certified(output)?;

        if !KVArtifact::meta_path(input).exists() {
            bail!(
                "refusing to scrub {}: no JSON sidecar with prompt metadata",
                input.display()
            );
        }
        let artifact = kv_io::read_kv_metadata(input)
            .with_context(|| format!("reading artifact metadata from {}", input.display()))?;
        if artifact.quantized {
            bail!(
                "refusing to scrub quantized artifact {}: scrubbing cannot preserve the quantized tensor layout without re-quantizing, so no dequantized copy will be written; scrub an unquantized artifact instead",
                input.display()
            );
        }

        eprintln!(
            "warning: scrub removes sidecar prompt text and token IDs only; it does not remove information encoded in KV tensors"
        );
        // Keep the token-ID fingerprints before dropping the raw token IDs.
        // They let a scrubbed public artifact remain prefix-searchable without
        // exposing the prompt tokens in the sidecar or on the wire.
        let preserved_prefixes = artifact
            .tokens
            .as_deref()
            .map(crate::hosted::prefix::prefix_hashes);
        let (cache, _) = kv_io::load_kv(input, &Device::Cpu)
            .with_context(|| format!("loading KV tensors from {}", input.display()))?;
        let mut written =
            kv_io::save_kv_with_meta(&cache, output, &artifact.model_name, None, None)?;
        written.prefix_hashes = preserved_prefixes.map(|hashes| SidecarPrefixHashes {
            prefix_64: hashes.prefix_64,
            prefix_256: hashes.prefix_256,
            prefix_512: hashes.prefix_512,
        });
        written.base_digest = artifact.base_digest.clone();
        written.artifact_kind = artifact.artifact_kind.clone();
        kv_io::write_meta(output, &written)?;

        let (source_prompt_stored, _) =
            markers::portal_wire(&artifact, artifact.certificate.as_ref());
        let mut certificate = match artifact.certificate {
            Some(certificate) => certificate,
            None => Certificate::from_layers(
                &cache,
                &artifact.model_name,
                &artifact.dtype,
                artifact.storage_dtype.as_deref(),
                false,
            )?,
        };
        let provenance = certificate.provenance.get_or_insert_with(|| Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored: false,
            scrubbed: false,
        });
        provenance.prompt_stored = source_prompt_stored;
        provenance.scrubbed = source_prompt_stored;
        if provenance.transform_chain.last().map(String::as_str) != Some("scrub") {
            provenance.transform_chain.push("scrub".to_string());
        }
        write_certificate(output, &certificate)?;

        println!(
            "Wrote scrubbed artifact {}; sidecar text/tokens removed, KV tensors unchanged",
            output.display()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};

    use super::*;
    use crate::cli::ScrubArgs;
    use crate::local::certificate;
    use crate::local::certificate::{
        CERTIFICATE_SCHEMA, Certificate, KvLayout, Provenance, Verification,
    };
    use crate::local::kv_io::{self, KVArtifact};
    use crate::local::kv_quant;

    fn make_cache() -> crate::models::KVCache {
        let device = Device::Cpu;
        vec![(
            Tensor::zeros((1, 2, 3, 8), DType::F16, &device).unwrap(),
            Tensor::zeros((1, 2, 3, 8), DType::F16, &device).unwrap(),
        )]
    }

    fn sample_provenance(scrubbed: bool) -> Provenance {
        Provenance {
            source: None,
            license: None,
            transform_chain: vec!["verify".to_string()],
            prompt_stored: true,
            scrubbed,
        }
    }

    fn sample_certificate(
        cache: &crate::models::KVCache,
        provenance: Option<Provenance>,
    ) -> Certificate {
        Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: cache.len(),
                num_kv_heads: 2,
                head_dim: 8,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            storage_codec: None,
            verification: Some(Verification::token_exact(8, true)),
            provenance,
        }
    }

    fn artifact(provenance: Option<Provenance>) -> KVArtifact {
        KVArtifact {
            phase: None,
            prefix_hashes: None,
            model_name: "test-model".to_string(),
            num_layers: 1,
            num_tokens: 3,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            nbytes: 100,
            quantized: false,
            prompt: Some("a stored prompt".to_string()),
            tokens: Some(vec![1, 2, 3]),
            certificate: provenance.map(|p| sample_certificate(&make_cache(), Some(p))),
            base_digest: None,
            artifact_kind: kv_io::default_artifact_kind(),
        }
    }

    #[test]
    fn audit_flags_stored_prompt() {
        let found = findings(&artifact(Some(sample_provenance(false))));
        let codes: Vec<&str> = found.iter().map(|f| f.code.as_str()).collect();
        assert!(
            codes.contains(&"sidecar_prompt_text"),
            "prompt text finding missing from {codes:?}"
        );
        assert!(
            codes.contains(&"sidecar_token_ids"),
            "token ID finding missing from {codes:?}"
        );
        assert!(
            codes.contains(&"unscrubbed_prompt_marker"),
            "provenance marker finding missing from {codes:?}"
        );
        for finding in &found {
            assert!(!finding.severity.is_empty(), "severity must be set");
            assert!(!finding.message.is_empty(), "message must be set");
        }

        // The provenance marker alone is enough: no sidecar text is needed.
        let mut marker_only = artifact(None);
        marker_only.prompt = None;
        marker_only.tokens = None;
        marker_only.certificate = Some(sample_certificate(
            &make_cache(),
            Some(sample_provenance(false)),
        ));
        let marker_findings = findings(&marker_only);
        let codes: Vec<&str> = marker_findings.iter().map(|f| f.code.as_str()).collect();
        assert_eq!(codes, vec!["unscrubbed_prompt_marker"]);
    }

    #[test]
    fn audit_treats_scrubbed_marker_as_non_authoritative_when_tokens_remain() {
        let mut stored = artifact(None);
        stored.prompt = None;
        stored.certificate = Some(sample_certificate(
            &make_cache(),
            Some(sample_provenance(true)),
        ));

        // Observed sidecar data wins over the self-reported marker.
        assert_eq!(
            markers::portal_wire(&stored, stored.certificate.as_ref()),
            (true, false)
        );
        let found = findings(&stored);
        let codes: Vec<&str> = found.iter().map(|f| f.code.as_str()).collect();
        assert!(
            codes.contains(&"sidecar_token_ids"),
            "stored tokens must still be reported, got {codes:?}"
        );
        assert!(
            codes.contains(&"unscrubbed_prompt_marker"),
            "conflicting marker must be reported, got {codes:?}"
        );
        let marker = found
            .iter()
            .find(|f| f.code == "unscrubbed_prompt_marker")
            .expect("marker finding");
        assert!(
            marker.message.to_lowercase().contains("conflict"),
            "marker finding must explain the conflict, got {}",
            marker.message
        );
    }

    #[test]
    fn audit_marker_only_scrubbed_is_clean() {
        let mut clean = artifact(None);
        clean.prompt = None;
        clean.tokens = None;
        clean.certificate = Some(sample_certificate(
            &make_cache(),
            Some(sample_provenance(true)),
        ));
        assert_eq!(
            markers::portal_wire(&clean, clean.certificate.as_ref()),
            (true, true)
        );
        assert!(findings(&clean).is_empty());
    }

    #[test]
    fn audit_clean_artifact_has_no_findings() {
        let mut clean = artifact(None);
        clean.prompt = None;
        clean.tokens = None;
        assert!(findings(&clean).is_empty());

        // A marker whose prompt has been scrubbed is not an unscrubbed marker.
        clean.certificate = Some(sample_certificate(
            &make_cache(),
            Some(sample_provenance(true)),
        ));
        assert!(findings(&clean).is_empty());
    }

    #[test]
    fn scrub_removes_prompt_and_tokens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.kv");
        let output = dir.path().join("scrubbed.kv");
        let cache = make_cache();
        let cert = sample_certificate(&cache, Some(sample_provenance(false)));
        kv_io::save_kv_with_meta(
            &cache,
            &input,
            "test-model",
            Some("secret prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        certificate::write_certificate(&input, &cert)?;

        let tensor_before = fs::read(&input)?;
        let sidecar_before = fs::read(KVArtifact::meta_path(&input))?;

        scrub::run(ScrubArgs {
            input: input.to_string_lossy().to_string(),
            output: output.to_string_lossy().to_string(),
        })?;

        let scrubbed = kv_io::read_kv_metadata(&output)?;
        assert_eq!(scrubbed.prompt, None, "sidecar prompt text must be removed");
        assert_eq!(scrubbed.tokens, None, "sidecar token IDs must be removed");
        let expected_hashes = crate::hosted::prefix::prefix_hashes(&[1, 2, 3]);
        let preserved = scrubbed
            .prefix_hashes
            .as_ref()
            .expect("scrub must preserve prefix fingerprints");
        assert_eq!(preserved.prefix_64, expected_hashes.prefix_64);
        assert_eq!(preserved.prefix_256, expected_hashes.prefix_256);
        assert_eq!(preserved.prefix_512, expected_hashes.prefix_512);
        let scrubbed_cert = scrubbed.certificate.as_ref().expect("scrubbed certificate");
        let provenance = scrubbed_cert
            .provenance
            .as_ref()
            .expect("scrubbed provenance");
        assert!(provenance.prompt_stored);
        assert!(provenance.scrubbed);
        assert_eq!(
            provenance.transform_chain.last().map(String::as_str),
            Some("scrub")
        );
        assert_eq!(scrubbed_cert.verification, cert.verification);
        assert_eq!(scrubbed_cert.model_config_sha256, cert.model_config_sha256);

        assert_eq!(fs::read(&input)?, tensor_before, "source tensors changed");
        assert_eq!(
            fs::read(KVArtifact::meta_path(&input))?,
            sidecar_before,
            "source sidecar changed"
        );
        assert_eq!(
            fs::read(&output)?,
            tensor_before,
            "scrubbing must not alter tensor bytes"
        );
        assert!(findings(&scrubbed).is_empty());
        Ok(())
    }

    #[test]
    fn scrub_refuses_output_that_resolves_to_source() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.kv");
        kv_io::save_kv_with_meta(&make_cache(), &input, "test-model", None, None)?;
        let sidecar_before = fs::read(KVArtifact::meta_path(&input))?;
        let alias = format!("{}/./source.kv", dir.path().display());
        let err = scrub::run(ScrubArgs {
            input: input.to_string_lossy().to_string(),
            output: alias,
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("different paths"),
            "expected same-file refusal, got: {err}"
        );
        assert_eq!(
            fs::read(KVArtifact::meta_path(&input))?,
            sidecar_before,
            "source sidecar must be untouched"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn scrub_refuses_hardlinked_output_without_touching_source() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.kv");
        let output = dir.path().join("hardlink.kv");
        kv_io::save_kv_with_meta(&make_cache(), &input, "test-model", None, None)?;
        std::fs::hard_link(&input, &output)?;
        std::fs::hard_link(
            KVArtifact::meta_path(&input),
            KVArtifact::meta_path(&output),
        )?;

        let tensor_before = fs::read(&input)?;
        let sidecar_before = fs::read(KVArtifact::meta_path(&input))?;
        let err = scrub::run(ScrubArgs {
            input: input.to_string_lossy().to_string(),
            output: output.to_string_lossy().to_string(),
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("different paths"),
            "hardlinked output must be refused, got: {err}"
        );
        assert_eq!(fs::read(&input)?, tensor_before, "source tensors changed");
        assert_eq!(
            fs::read(KVArtifact::meta_path(&input))?,
            sidecar_before,
            "source sidecar changed"
        );
        Ok(())
    }

    #[test]
    fn scrub_of_clean_artifact_makes_no_historical_claim() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("clean.kv");
        let output = dir.path().join("scrubbed-clean.kv");
        kv_io::save_kv_with_meta(&make_cache(), &input, "test-model", None, None)?;

        scrub::run(ScrubArgs {
            input: input.to_string_lossy().to_string(),
            output: output.to_string_lossy().to_string(),
        })?;

        let scrubbed = kv_io::read_kv_metadata(&output)?;
        let provenance = scrubbed
            .certificate
            .as_ref()
            .and_then(|cert| cert.provenance.as_ref())
            .expect("scrubbed provenance");
        assert!(
            !provenance.prompt_stored,
            "a clean artifact has no prompt history to report"
        );
        assert!(!provenance.scrubbed);
        assert_eq!(
            provenance.transform_chain.last().map(String::as_str),
            Some("scrub")
        );
        assert!(findings(&scrubbed).is_empty());
        Ok(())
    }

    #[test]
    fn scrub_refuses_quantized_source() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("quantized.kv");
        let quantized = kv_quant::quantize_kv(&make_cache())?;
        kv_io::save_quantized_kv_with_meta(
            &quantized,
            &input,
            "test-model",
            kv_io::QuantDtype::Float(DType::F16),
            Some("secret prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        let err = scrub::run(ScrubArgs {
            input: input.to_string_lossy().to_string(),
            output: dir.path().join("out.kv").to_string_lossy().to_string(),
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("quantized"),
            "expected fail-closed error, got: {err}"
        );
        Ok(())
    }

    #[test]
    fn scrub_refuses_certified_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.kv");
        let output = dir.path().join("certified.kv");
        let cache = make_cache();
        kv_io::save_kv_with_meta(&cache, &input, "test-model", None, None)?;
        kv_io::save_kv_with_meta(&cache, &output, "test-model", None, None)?;
        certificate::write_certificate(&output, &sample_certificate(&cache, None))?;
        let err = scrub::run(ScrubArgs {
            input: input.to_string_lossy().to_string(),
            output: output.to_string_lossy().to_string(),
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("already certified"),
            "expected certified output refusal, got: {err}"
        );
        Ok(())
    }
}
