use crate::config::Config;
use crate::hosted::api::{ApiClient, UploadMeta};
use crate::hosted::prefix::{content_digest, prefix_hashes};
use crate::hosted::transfer::{HttpTransfer, Transfer};
use crate::local::certificate::{self, Provenance};
use crate::local::kv_io;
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

/// A sidecar-declared delta keeps its kind even with an explicit `--parent`.
/// Ordinary artifacts are marked as derivatives only when `--parent` is given.
fn artifact_kind_for_upload(artifact_kind: &str, parent: Option<&str>) -> Option<String> {
    if artifact_kind == "delta" {
        Some("delta".to_string())
    } else {
        parent.map(|_| "derived".to_string())
    }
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

    let tokens = artifact.tokens.as_deref().unwrap_or(&[]);
    let prefixes = prefix_hashes(tokens);
    let digest = content_digest(&artifact, &sha256);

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
        artifact_kind: artifact_kind_for_upload(&artifact.artifact_kind, args.parent.as_deref()),
        content_digest: Some(digest),
        prefix_64: prefixes.prefix_64,
        prefix_256: prefixes.prefix_256,
        prefix_512: prefixes.prefix_512,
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

    #[test]
    fn sidecar_delta_kind_is_forwarded_without_overriding_parent() {
        assert_eq!(
            artifact_kind_for_upload("delta", None).as_deref(),
            Some("delta")
        );
        assert_eq!(
            artifact_kind_for_upload("delta", Some("parent-123")).as_deref(),
            Some("delta")
        );
        assert_eq!(artifact_kind_for_upload("artifact", None), None);
        assert_eq!(
            artifact_kind_for_upload("artifact", Some("parent-123")).as_deref(),
            Some("derived")
        );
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
