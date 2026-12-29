use crate::config::Config;
use crate::hosted::api::{ApiClient, UploadMeta};
use crate::hosted::prefix::{artifact_prefix_hashes, content_digest};
use crate::hosted::transfer::{HttpTransfer, Transfer};
use crate::hosted::truth;
use crate::local::certificate::{self, Provenance};
use crate::local::kv_io::{self, KVArtifact};
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::PathBuf;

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

/// Inputs to the local-to-Portal upload Seam, kept independent of CLI parsing
/// so the wire values can be exercised against a mock Portal.
#[derive(Debug, Clone)]
pub(crate) struct UploadSpec {
    pub path: PathBuf,
    pub name: String,
    pub visibility: String,
    pub parent: Option<String>,
    pub transform: Option<String>,
    pub source: Option<String>,
    pub license: Option<String>,
}

struct PreparedUpload {
    meta: UploadMeta,
    file: File,
    sha256: String,
    size_bytes: u64,
    display_path: String,
}

/// Read the artifact once and derive every Portal wire value through the
/// marker truth Module. Presence of an empty token vector counts as storage.
fn prepare_upload(spec: &UploadSpec) -> Result<PreparedUpload> {
    let path = &spec.path;
    let artifact = kv_io::read_kv_metadata(path)
        .with_context(|| format!("failed to read artifact metadata from {}", path.display()))?;
    reject_delta_upload(&artifact)?;

    let mut certificate = certificate::read_certificate(path)
        .with_context(|| format!("failed to read certificate from {}", path.display()))?;
    if spec.source.is_some() || spec.license.is_some() || spec.transform.is_some() {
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
        if spec.source.is_some() {
            provenance.source = spec.source.clone();
        }
        if spec.license.is_some() {
            provenance.license = spec.license.clone();
        }
        if let Some(transform) = &spec.transform {
            provenance.transform_chain.push(transform.clone());
        }
    }

    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let size_bytes = file
        .metadata()
        .with_context(|| format!("failed to read metadata for {}", path.display()))?
        .len();

    let sha256 = {
        let mut reader = std::io::BufReader::new(&file);
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = reader
                .read(&mut buf)
                .with_context(|| format!("failed to read {} while hashing", path.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hex::encode(hasher.finalize())
    };

    // The Portal wire must not carry a claim the truth Module will not honor.
    let certificate = truth::forwarded_certificate(certificate.as_ref(), artifact.num_tokens);
    let prefixes = artifact_prefix_hashes(&artifact);
    let digest = content_digest(&artifact, &sha256);
    let markers = crate::local::markers::from_artifact(&artifact, certificate.as_ref());

    let meta = UploadMeta {
        name: spec.name.clone(),
        size_bytes,
        sha256: sha256.clone(),
        dtype: artifact.dtype,
        storage_dtype: artifact.storage_dtype,
        num_tokens: artifact.num_tokens,
        num_layers: artifact.num_layers,
        quantized: artifact.quantized,
        visibility: spec.visibility.clone(),
        certificate,
        parent_artifact_id: spec.parent.clone(),
        artifact_kind: artifact_kind_for_parent(spec.parent.as_deref()),
        content_digest: Some(digest),
        prefix_64: prefixes.prefix_64,
        prefix_256: prefixes.prefix_256,
        prefix_512: prefixes.prefix_512,
        prompt_stored: markers.prompt_stored,
        scrubbed: markers.scrubbed,
    };

    Ok(PreparedUpload {
        meta,
        file,
        sha256,
        size_bytes,
        display_path: spec.path.to_string_lossy().to_string(),
    })
}

/// One upload Adapter over the Portal Seam. Returns whether the Portal
/// deduplicated the Artifact, in which case no tensor bytes are transferred.
fn upload_prepared(
    prepared: PreparedUpload,
    client: &mut ApiClient,
    spec: &UploadSpec,
) -> Result<bool> {
    let PreparedUpload {
        meta,
        mut file,
        sha256,
        size_bytes,
        display_path,
    } = prepared;
    let init = client
        .init_upload(&meta)
        .context("failed to initiate upload")?;
    if init.deduplicated {
        println!(
            "Artifact already exists as {} (deduplicated)",
            init.artifact_id
        );
        if let Some(warning) = ignored_lineage_flags_warning(
            spec.parent.as_deref(),
            spec.transform.as_deref(),
            spec.source.as_deref(),
            spec.license.as_deref(),
        ) {
            eprintln!("warning: {warning}");
        }
        return Ok(true);
    }
    println!("uploading to {}", init.upload_url);

    file.rewind()
        .with_context(|| format!("failed to rewind {display_path}"))?;

    HttpTransfer::new()
        .upload(&init.upload_url, Box::new(file), size_bytes)
        .context("failed to upload artifact")?;

    client
        .complete_upload(&init.artifact_id, Some(&sha256), Some(size_bytes))
        .context("upload completed but server-side verification failed")?;

    println!("Uploaded {} as artifact {}", display_path, init.artifact_id);
    Ok(false)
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
    println!(
        "uploading artifact to org: {}, project: {}",
        cfg.default_org, cfg.default_project
    );
    let spec = UploadSpec {
        path: PathBuf::from(&args.path),
        name: args.name,
        visibility: args.visibility,
        parent: args.parent,
        transform: args.transform,
        source: args.source,
        license: args.license,
    };
    let prepared = prepare_upload(&spec)?;
    let mut client = ApiClient::new(cfg)?;
    upload_prepared(prepared, &mut client, &spec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hosted::credential_store::StaticCredentialStore;
    use crate::local::certificate::{CERTIFICATE_SCHEMA, Certificate, KvLayout, Provenance};
    use mockito::Matcher;
    use serde_json::json;

    fn artifact_of_kind(kind: &str) -> KVArtifact {
        KVArtifact {
            phase: None,
            prefix_hashes: None,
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
            storage_codec: None,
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
        crate::local::markers::portal_wire(artifact, artifact.certificate.as_ref())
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

    fn fixture_spec(dir: &tempfile::TempDir) -> UploadSpec {
        let path = dir.path().join("fixture.kv");
        let device = candle_core::Device::Cpu;
        let cache = vec![(
            candle_core::Tensor::zeros((1, 2, 1, 8), candle_core::DType::F16, &device).unwrap(),
            candle_core::Tensor::zeros((1, 2, 1, 8), candle_core::DType::F16, &device).unwrap(),
        )];
        kv_io::save_kv_with_meta(&cache, &path, "test-model", None, Some(Vec::new())).unwrap();
        let cert = Certificate {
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
            storage_codec: None,
            verification: None,
            provenance: Some(Provenance {
                source: None,
                license: None,
                transform_chain: Vec::new(),
                prompt_stored: true,
                scrubbed: true,
            }),
        };
        certificate::write_certificate(&path, &cert).unwrap();
        UploadSpec {
            path,
            name: "fixture".to_string(),
            visibility: "private".to_string(),
            parent: None,
            transform: None,
            source: None,
            license: None,
        }
    }

    fn seam_client(server: &mockito::Server) -> ApiClient {
        let base = server.url();
        let cfg = Config::load(
            Some(base.clone()),
            Some(base),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();
        ApiClient::with_credential_store(
            cfg,
            Box::new(StaticCredentialStore::api_key(
                "kv_test_key_123".to_string(),
            )),
        )
        .unwrap()
    }

    fn marker_wire_matcher() -> Matcher {
        Matcher::PartialJson(json!({
            "metadata": {"name": "fixture", "prompt_stored": true, "scrubbed": false}
        }))
    }

    #[test]
    fn empty_token_sidecar_wires_presence_over_forged_scrubbed_marker() {
        let dir = tempfile::tempdir().unwrap();
        let spec = fixture_spec(&dir);
        let prepared = prepare_upload(&spec).unwrap();
        assert!(prepared.meta.prompt_stored);
        assert!(!prepared.meta.scrubbed);

        let mut server = mockito::Server::new();
        let upload_url = format!("{}/upload", server.url());
        let init = server
            .mock("POST", "/api/v1/artifacts/upload-url")
            .match_header("authorization", "Bearer kv_test_key_123")
            .match_body(marker_wire_matcher())
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(format!(r#"{{"artifact_id":"a1","url":"{upload_url}"}}"#))
            .create();
        let transfer = server.mock("PUT", "/upload").with_status(200).create();
        let confirm = server
            .mock("POST", "/api/v1/artifacts/a1/confirm-upload")
            .with_status(200)
            .create();

        let mut client = seam_client(&server);
        assert!(!upload_prepared(prepared, &mut client, &spec).unwrap());
        init.assert();
        transfer.assert();
        confirm.assert();
    }

    #[test]
    fn deduplicated_upload_keeps_marker_wire_values_and_skips_transfer() {
        let dir = tempfile::tempdir().unwrap();
        let mut spec = fixture_spec(&dir);
        spec.parent = Some("parent-1".to_string());
        spec.transform = Some("scrub".to_string());
        let prepared = prepare_upload(&spec).unwrap();

        let mut server = mockito::Server::new();
        let init = server
            .mock("POST", "/api/v1/artifacts/upload-url")
            .match_body(marker_wire_matcher())
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"artifact_id":"a1","deduplicated":true}"#)
            .create();
        let no_transfer = server.mock("PUT", "/upload").expect(0).create();
        let no_confirm = server
            .mock("POST", "/api/v1/artifacts/a1/confirm-upload")
            .expect(0)
            .create();

        let mut client = seam_client(&server);
        assert!(upload_prepared(prepared, &mut client, &spec).unwrap());
        init.assert();
        no_transfer.assert();
        no_confirm.assert();
        assert!(
            ignored_lineage_flags_warning(
                spec.parent.as_deref(),
                spec.transform.as_deref(),
                None,
                None
            )
            .is_some(),
            "deduplicated uploads must warn that lineage flags were ignored"
        );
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
            storage_codec: None,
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
