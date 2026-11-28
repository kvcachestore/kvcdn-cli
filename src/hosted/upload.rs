use crate::config::Config;
use crate::hosted::api::{ApiClient, UploadMeta};
use crate::hosted::prefix::{content_digest, prefix_hashes};
use crate::hosted::transfer::{HttpTransfer, Transfer};
use crate::hosted::truth;
use crate::local::certificate::{self, Provenance};
use crate::local::kv_io::{self, KVArtifact};
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek};

/// Lineage/provenance flags cannot be attached to an already existing
/// artifact. Returns the warning text when a deduplicated upload would
/// otherwise silently drop them.
pub(crate) fn ignored_lineage_flags_warning(
    parent: Option<&str>,
    transform: Option<&str>,
    source: Option<&str>,
    license: Option<&str>,
) -> Option<String> {
    let mut supplied = Vec::new();
    for (flag, value) in [
        ("--parent", parent),
        ("--transform", transform),
        ("--source", source),
        ("--license", license),
    ] {
        if value.is_some() {
            supplied.push(flag);
        }
    }
    if supplied.is_empty() {
        None
    } else {
        let verb = if supplied.len() == 1 { "was" } else { "were" };
        Some(format!(
            "no new artifact was created; {} {} NOT applied to the existing artifact",
            supplied.join(", "),
            verb
        ))
    }
}

/// Deltas are local-only: hosted downloads have no sidecar, so a remote delta
/// would lose its base identity, and upload dedup does not bind `base_digest`.
/// Users must upload the reconstructed `apply` output instead.
fn reject_delta_upload(artifact: &KVArtifact) -> Result<()> {
    if artifact.artifact_kind == "delta" {
        bail!(
            "delta artifacts are local-only and cannot be uploaded; run `kvcdn apply` and upload the reconstructed artifact instead"
        );
    }
    Ok(())
}

/// Ordinary artifacts with an explicit --parent are derivatives, as before
/// delta artifacts existed.
fn artifact_kind_for_parent(parent: Option<&str>) -> Option<String> {
    parent.map(|_| "derived".to_string())
}

pub fn run(args: crate::cli::UploadArgs) -> Result<()> {
    let cfg = Config::load(
        args.api_url,
        args.issuer_url,
        args.client_id,
        args.org,
        args.project,
        args.api_key,
    )?;

    cfg.require_hosted()?;
    let org = cfg.default_org.clone();
    let project = cfg.default_project.clone();
    let path = &args.path;

    // Read artifact metadata, then hash and upload the file using a single handle.
    let artifact = kv_io::read_kv_metadata(path)
        .with_context(|| format!("failed to read artifact metadata from {path}"))?;
    reject_delta_upload(&artifact)?;

    let mut certificate = certificate::read_certificate(path)
        .with_context(|| format!("failed to read certificate from {path}"))?;
    if args.source.is_some() || args.license.is_some() || args.transform.is_some() {
        let Some(cert) = certificate.as_mut() else {
            bail!("artifact has no certificate; provenance flags require a certified artifact");
        };
        let provenance = cert.provenance.get_or_insert_with(|| Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored: false,
            scrubbed: false,
        });
        if args.source.is_some() {
            provenance.source = args.source.clone();
        }
        if args.license.is_some() {
            provenance.license = args.license.clone();
        }
        if let Some(transform) = &args.transform {
            provenance.transform_chain.push(transform.clone());
        }
    }

    let mut file = File::open(path).with_context(|| format!("failed to open {path}"))?;
    let size_bytes = file
        .metadata()
        .with_context(|| format!("failed to read metadata for {path}"))?
        .len();

    let sha256 = {
        let mut reader = std::io::BufReader::new(&file);
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = reader
                .read(&mut buf)
                .with_context(|| format!("failed to read {path} while hashing"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hex::encode(hasher.finalize())
    };

    // The Portal wire must not carry a claim the truth Module will not honor.
    let certificate = truth::forwarded_certificate(certificate.as_ref(), artifact.num_tokens);
    let tokens = artifact.tokens.as_deref().unwrap_or(&[]);
    let prefixes = prefix_hashes(tokens);
    let digest = content_digest(&artifact, &sha256);
    // Forward the sidecar's prompt state truthfully: the portal rejects public
    // uploads of stored prompts that are not marked as scrubbed.
    let (prompt_stored, scrubbed) = certificate::prompt_state(
        artifact.prompt.is_some(),
        artifact.tokens.is_some(),
        certificate
            .as_ref()
            .and_then(|certificate| certificate.provenance.as_ref()),
    );

    let meta = UploadMeta {
        name: args.name,
        size_bytes,
        sha256: sha256.clone(),
        dtype: artifact.dtype,
        storage_dtype: artifact.storage_dtype,
        num_tokens: artifact.num_tokens,
        num_layers: artifact.num_layers,
        quantized: artifact.quantized,
        visibility: args.visibility.clone(),
        certificate,
        parent_artifact_id: args.parent.clone(),
        artifact_kind: artifact_kind_for_parent(args.parent.as_deref()),
        content_digest: Some(digest),
        prefix_64: prefixes.prefix_64,
        prefix_256: prefixes.prefix_256,
        prefix_512: prefixes.prefix_512,
        prompt_stored,
        scrubbed,
    };

    let mut client = ApiClient::new(cfg)?;
    let init = client
        .init_upload(&meta)
        .context("failed to initiate upload")?;
    if init.deduplicated {
        println!(
            "Artifact already exists as {} (deduplicated)",
            init.artifact_id
        );
        if let Some(warning) = ignored_lineage_flags_warning(
            args.parent.as_deref(),
            args.transform.as_deref(),
            args.source.as_deref(),
            args.license.as_deref(),
        ) {
            eprintln!("warning: {warning}");
        }
        return Ok(());
    }
    println!(
        "uploading to {} (org: {}, project: {})",
        init.upload_url, org, project
    );

    file.rewind()
        .with_context(|| format!("failed to rewind {path}"))?;

    HttpTransfer::new()
        .upload(&init.upload_url, Box::new(file), size_bytes)
        .context("failed to upload artifact")?;

    client
        .complete_upload(&init.artifact_id, Some(&sha256), Some(size_bytes))
        .context("upload completed but server-side verification failed")?;

    println!("Uploaded {} as artifact {}", args.path, init.artifact_id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::certificate::{CERTIFICATE_SCHEMA, Certificate, KvLayout, Provenance};

    fn artifact_of_kind(kind: &str) -> KVArtifact {
        KVArtifact {
            model_name: "test-model".to_string(),
            num_layers: 1,
            num_tokens: 1,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            nbytes: 1,
            quantized: false,
            prompt: None,
            tokens: None,
            certificate: None,
            base_digest: None,
            artifact_kind: kind.to_string(),
        }
    }

    #[test]
    fn upload_refuses_delta_artifact() {
        let err = reject_delta_upload(&artifact_of_kind("delta"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("local-only"),
            "deltas must not be uploaded, got: {err}"
        );
        assert!(
            err.contains("apply"),
            "error should direct users to the apply output, got: {err}"
        );
        assert!(reject_delta_upload(&artifact_of_kind("artifact")).is_ok());
    }

    fn certificate_with_provenance(prompt_stored: bool, scrubbed: bool) -> Certificate {
        Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: 1,
                num_kv_heads: 2,
                head_dim: 8,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            verification: None,
            provenance: Some(Provenance {
                source: None,
                license: None,
                transform_chain: vec!["scrub".to_string()],
                prompt_stored,
                scrubbed,
            }),
        }
    }

    fn markers(artifact: &KVArtifact) -> (bool, bool) {
        certificate::prompt_state(
            artifact.prompt.is_some(),
            artifact.tokens.is_some(),
            artifact
                .certificate
                .as_ref()
                .and_then(|cert| cert.provenance.as_ref()),
        )
    }

    #[test]
    fn stored_prompt_artifact_uploads_with_marker_and_scrubbed_one_sets_scrubbed() {
        let mut stored = artifact_of_kind("artifact");
        stored.prompt = Some("secret prompt".to_string());
        stored.tokens = Some(vec![1, 2, 3]);
        let (prompt_stored, scrubbed) = markers(&stored);
        assert!(prompt_stored);
        assert!(!scrubbed);
        let meta = UploadMeta {
            name: "stored".to_string(),
            prompt_stored,
            scrubbed,
            ..Default::default()
        };
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(json["prompt_stored"], true);
        assert_eq!(json["scrubbed"], false);

        let mut scrubbed_artifact = artifact_of_kind("artifact");
        scrubbed_artifact.certificate = Some(certificate_with_provenance(true, true));
        let (prompt_stored, scrubbed) = markers(&scrubbed_artifact);
        assert!(prompt_stored);
        assert!(scrubbed);
        let meta = UploadMeta {
            name: "scrubbed".to_string(),
            prompt_stored,
            scrubbed,
            ..Default::default()
        };
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(json["prompt_stored"], true);
        assert_eq!(json["scrubbed"], true);
    }

    #[test]
    fn stored_sidecar_data_overrides_a_forged_scrubbed_marker() {
        let mut artifact = artifact_of_kind("artifact");
        artifact.prompt = Some("still stored".to_string());
        artifact.tokens = Some(vec![7, 8, 9]);
        artifact.certificate = Some(certificate_with_provenance(true, true));

        let (prompt_stored, scrubbed) = markers(&artifact);
        assert!(prompt_stored);
        assert!(
            !scrubbed,
            "a scrubbed marker cannot override physically stored prompt data"
        );
        let meta = UploadMeta {
            name: "forged-marker".to_string(),
            prompt_stored,
            scrubbed,
            ..Default::default()
        };
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(json["prompt_stored"], true);
        assert_eq!(json["scrubbed"], false);
    }

    #[test]
    fn upload_certificate_drops_a_forged_verification_before_wire_forwarding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("forged.kv");
        let cert = Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: crate::local::certificate::KvLayout {
                num_layers: 1,
                num_kv_heads: 2,
                head_dim: 8,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            verification: Some(crate::local::certificate::Verification {
                method: "prefix-match".to_string(),
                passed: true,
                tokens: 1,
                max_abs_logit_delta: 0.0,
            }),
            provenance: None,
        };
        let cache = vec![(
            candle_core::Tensor::zeros(
                (1, 2, 1, 8),
                candle_core::DType::F16,
                &candle_core::Device::Cpu,
            )
            .unwrap(),
            candle_core::Tensor::zeros(
                (1, 2, 1, 8),
                candle_core::DType::F16,
                &candle_core::Device::Cpu,
            )
            .unwrap(),
        )];
        kv_io::save_kv_with_meta(&cache, &path, "test-model", None, None).unwrap();
        certificate::write_certificate(&path, &cert).unwrap();
        let read = certificate::read_certificate(&path).unwrap().unwrap();

        let forwarded = crate::hosted::truth::forwarded_certificate(Some(&read), 1).unwrap();
        assert_eq!(forwarded.verification, None);
        assert_eq!(forwarded.model_name, "test-model");
    }

    #[test]
    fn ordinary_parent_marks_derived() {
        assert_eq!(
            artifact_kind_for_parent(Some("parent-123")).as_deref(),
            Some("derived")
        );
        assert_eq!(artifact_kind_for_parent(None), None);
    }

    #[test]
    fn dedup_warning_only_when_lineage_flags_were_supplied() {
        assert!(ignored_lineage_flags_warning(None, None, None, None).is_none());

        let cases = [
            (
                "parent",
                ignored_lineage_flags_warning(Some("p"), None, None, None),
            ),
            (
                "transform",
                ignored_lineage_flags_warning(None, Some("t"), None, None),
            ),
            (
                "source",
                ignored_lineage_flags_warning(None, None, Some("s"), None),
            ),
            (
                "license",
                ignored_lineage_flags_warning(None, None, None, Some("l")),
            ),
        ];
        for (flag, warning) in cases {
            let warning = warning.unwrap_or_else(|| panic!("no warning for --{flag}"));
            assert!(
                warning.contains(&format!("--{flag}")),
                "warning was {warning}"
            );
            assert!(
                warning.contains("no new artifact was created"),
                "warning was {warning}"
            );
            assert!(warning.contains("NOT applied"), "warning was {warning}");
        }

        let all = ignored_lineage_flags_warning(Some("p"), Some("t"), Some("s"), Some("l"))
            .expect("warning for all lineage flags");
        for flag in ["--parent", "--transform", "--source", "--license"] {
            assert!(all.contains(flag), "warning was {all}");
        }
    }
}
