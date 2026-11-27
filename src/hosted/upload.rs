use crate::config::Config;
use crate::hosted::api::{ApiClient, UploadMeta};
use crate::hosted::transfer::{HttpTransfer, Transfer};
use crate::local::certificate::{self, Provenance};
use crate::local::kv_io;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek};

#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixHashes {
    prefix_64: Option<String>,
    prefix_256: Option<String>,
    prefix_512: Option<String>,
}

fn token_digest(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hex::encode(hasher.finalize())
}

fn prefix_hashes(tokens: &[u32]) -> PrefixHashes {
    if tokens.is_empty() {
        return PrefixHashes {
            prefix_64: None,
            prefix_256: None,
            prefix_512: None,
        };
    }
    let fingerprint = |n: usize| Some(token_digest(&tokens[..tokens.len().min(n)]));
    PrefixHashes {
        prefix_64: fingerprint(64),
        prefix_256: fingerprint(256),
        prefix_512: fingerprint(512),
    }
}

fn content_digest(tokens: &[u32], file_sha256: &str) -> String {
    if tokens.is_empty() {
        file_sha256.to_string()
    } else {
        token_digest(tokens)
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
    let digest = content_digest(tokens, &sha256);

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
        artifact_kind: args.parent.as_ref().map(|_| "derived".to_string()),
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

    fn reference_digest(tokens: &[u32]) -> String {
        let mut hasher = Sha256::new();
        for token in tokens {
            hasher.update(token.to_le_bytes());
        }
        hex::encode(hasher.finalize())
    }

    #[test]
    fn prefix_hash_uses_sha256_of_little_endian_u32_tokens() {
        let tokens = [1u32, 2, 3, 0x0102_0304];
        let hashes = prefix_hashes(&tokens);
        let expected = reference_digest(&tokens);
        assert_eq!(hashes.prefix_64.as_deref(), Some(expected.as_str()));
        assert_eq!(
            hashes.prefix_64.as_deref(),
            Some("fba827db1c52c666397ba91ab0a87f120c9bc92a7547bd445c69ce49ea74cbc5")
        );
    }

    #[test]
    fn prefix_hash_truncates_to_64_256_and_512_tokens() {
        let tokens: Vec<u32> = (0..600).collect();
        let hashes = prefix_hashes(&tokens);
        assert_eq!(hashes.prefix_64, Some(reference_digest(&tokens[..64])));
        assert_eq!(hashes.prefix_256, Some(reference_digest(&tokens[..256])));
        assert_eq!(hashes.prefix_512, Some(reference_digest(&tokens[..512])));
    }

    #[test]
    fn prefix_hash_hashes_what_exists_for_short_token_lists() {
        let tokens = [7u32, 11];
        let hashes = prefix_hashes(&tokens);
        let expected = reference_digest(&tokens);
        assert_eq!(hashes.prefix_64.as_deref(), Some(expected.as_str()));
        assert_eq!(hashes.prefix_256.as_deref(), Some(expected.as_str()));
        assert_eq!(hashes.prefix_512.as_deref(), Some(expected.as_str()));
    }

    #[test]
    fn prefix_hash_with_no_tokens_is_none() {
        let hashes = prefix_hashes(&[]);
        assert_eq!(
            hashes,
            PrefixHashes {
                prefix_64: None,
                prefix_256: None,
                prefix_512: None
            }
        );
    }

    #[test]
    fn certificate_in_upload_content_digest_prefers_tokens() {
        let tokens = [7u32, 11, 13];
        assert_eq!(
            content_digest(&tokens, "file-digest"),
            reference_digest(&tokens)
        );
        assert_eq!(content_digest(&[], "file-digest"), "file-digest");
        assert_eq!(token_digest(&tokens), reference_digest(&tokens));
    }
}
