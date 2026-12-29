use crate::local::kv_io::{KVArtifact, SidecarPrefixHashes};
use sha2::{Digest, Sha256};

/// Token-ID fingerprints for the first N tokens of a prompt. These are only
/// used for prefix search and deliberately ignore model/dtype identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrefixHashes {
    pub(crate) prefix_64: Option<String>,
    pub(crate) prefix_256: Option<String>,
    pub(crate) prefix_512: Option<String>,
}

pub(crate) fn token_digest(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hex::encode(hasher.finalize())
}

pub(crate) fn prefix_hashes(tokens: &[u32]) -> PrefixHashes {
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

/// Prefix hashes for an artifact about to be uploaded. Verify artifacts carry
/// raw token IDs; scrubbed artifacts carry only the fingerprints derived from
/// those IDs before they were removed.
pub(crate) fn artifact_prefix_hashes(artifact: &KVArtifact) -> PrefixHashes {
    if let Some(tokens) = artifact.tokens.as_deref() {
        return prefix_hashes(tokens);
    }
    match &artifact.prefix_hashes {
        Some(SidecarPrefixHashes {
            prefix_64,
            prefix_256,
            prefix_512,
        }) => PrefixHashes {
            prefix_64: prefix_64.clone(),
            prefix_256: prefix_256.clone(),
            prefix_512: prefix_512.clone(),
        },
        None => PrefixHashes {
            prefix_64: None,
            prefix_256: None,
            prefix_512: None,
        },
    }
}

/// Append one labelled field to the digest hasher. Both the label and the
/// value are length-prefixed so no combination of field values can produce
/// the same byte stream as a different combination.
fn hash_field(hasher: &mut Sha256, label: &str, value: &[u8]) {
    hasher.update((label.len() as u64).to_le_bytes());
    hasher.update(label.as_bytes());
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

/// Versioned dedup identity of an uploaded artifact. Tokens alone are not
/// sufficient: the same token IDs can be reused across models and across
/// quantized variants of one context. Bump the version tag whenever the
/// canonical field set changes.
pub(crate) fn content_digest(artifact: &KVArtifact, file_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hash_field(&mut hasher, "version", b"v2");
    hash_field(&mut hasher, "model_name", artifact.model_name.as_bytes());
    hash_field(&mut hasher, "dtype", artifact.dtype.as_bytes());
    hash_field(
        &mut hasher,
        "storage_dtype",
        artifact.storage_dtype.as_deref().unwrap_or("").as_bytes(),
    );
    hash_field(
        &mut hasher,
        "quantized",
        if artifact.quantized {
            b"true"
        } else {
            b"false"
        },
    );
    hash_field(
        &mut hasher,
        "num_layers",
        &(artifact.num_layers as u64).to_le_bytes(),
    );
    hash_field(
        &mut hasher,
        "num_tokens",
        &(artifact.num_tokens as u64).to_le_bytes(),
    );
    let tokens = artifact.tokens.as_deref().unwrap_or(&[]);
    let token_identity = if tokens.is_empty() {
        file_sha256.to_string()
    } else {
        token_digest(tokens)
    };
    hash_field(
        &mut hasher,
        "token_ids_or_file_sha256",
        token_identity.as_bytes(),
    );
    hex::encode(hasher.finalize())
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

    fn sample_artifact() -> KVArtifact {
        KVArtifact {
            phase: None,
            prefix_hashes: None,
            model_name: "Qwen/Qwen3-0.6B".to_string(),
            num_layers: 28,
            num_tokens: 128,
            dtype: "F16".to_string(),
            storage_dtype: None,
            nbytes: 4096,
            quantized: false,
            prompt: None,
            tokens: Some(vec![1, 2, 3, 0x0102_0304]),
            certificate: None,
            base_digest: None,
            artifact_kind: crate::local::kv_io::default_artifact_kind(),
        }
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
    fn prefix_digest_matches_the_portal_golden_vectors() {
        // Shared verbatim with the Portal prefix tests: little-endian u32
        // token IDs hashed with SHA-256, with no model or dtype identity.
        assert_eq!(
            token_digest(&[1, 2, 3]),
            "4636993d3e1da4e9d6b8f87b79e8f7c6d018580d52661950eabc3845c5897a4d"
        );
        assert_eq!(
            token_digest(&[7]),
            "e8613f5a5bc9f9feeda32a8e7c80b69dd4878e47b6a91723fb15eb84236b6a2b"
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
    fn artifact_prefix_hashes_use_sidecar_fingerprints_after_scrub() {
        let mut artifact = sample_artifact();
        let expected = prefix_hashes(artifact.tokens.as_deref().unwrap());
        artifact.tokens = None;
        artifact.prefix_hashes = Some(SidecarPrefixHashes {
            prefix_64: expected.prefix_64.clone(),
            prefix_256: expected.prefix_256.clone(),
            prefix_512: expected.prefix_512.clone(),
        });
        assert_eq!(artifact_prefix_hashes(&artifact), expected);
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
    fn content_digest_binds_model_dtype_quantization_and_shape() {
        let base = sample_artifact();
        let base_digest = content_digest(&base, "file-sha");
        let mut different_model = base.clone();
        different_model.model_name = "meta-llama/Llama-3.2-1B".to_string();
        let mut different_dtype = base.clone();
        different_dtype.dtype = "I8".to_string();
        let mut different_storage_dtype = base.clone();
        different_storage_dtype.storage_dtype = Some("I8".to_string());
        let mut different_quantized = base.clone();
        different_quantized.quantized = true;
        let mut different_layers = base.clone();
        different_layers.num_layers += 1;
        let mut different_token_count = base.clone();
        different_token_count.num_tokens += 1;

        let cases = [
            ("model", &different_model),
            ("dtype", &different_dtype),
            ("storage_dtype", &different_storage_dtype),
            ("quantized", &different_quantized),
            ("num_layers", &different_layers),
            ("num_tokens", &different_token_count),
        ];
        for (label, artifact) in cases {
            assert_ne!(
                content_digest(artifact, "file-sha"),
                base_digest,
                "changing {label} must produce a different content digest"
            );
        }
    }

    #[test]
    fn content_digest_is_deterministic_for_identical_inputs() {
        let artifact = sample_artifact();
        assert_eq!(
            content_digest(&artifact, "file-sha"),
            content_digest(&artifact, "file-sha")
        );
    }

    #[test]
    fn content_digest_is_lowercase_64_char_hex() {
        let digest = content_digest(&sample_artifact(), "file-sha");
        assert_eq!(digest.len(), 64, "digest was {digest}");
        assert!(
            digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "digest was not lowercase hex: {digest}"
        );
    }

    #[test]
    fn content_digest_falls_back_to_file_sha256_when_tokens_absent() {
        let mut no_tokens = sample_artifact();
        no_tokens.tokens = None;
        let digest = content_digest(&no_tokens, "file-sha-a");
        assert_eq!(digest, content_digest(&no_tokens, "file-sha-a"));
        assert_ne!(
            digest,
            content_digest(&no_tokens, "file-sha-b"),
            "artifacts without tokens must be keyed by the file sha256"
        );
        let mut different_shape = no_tokens.clone();
        different_shape.num_layers += 1;
        assert_ne!(
            digest,
            content_digest(&different_shape, "file-sha-a"),
            "identity fields still matter when tokens are absent"
        );
        let mut empty_tokens = no_tokens.clone();
        empty_tokens.tokens = Some(Vec::new());
        assert_eq!(digest, content_digest(&empty_tokens, "file-sha-a"));
        assert_ne!(
            digest,
            reference_digest(&[]),
            "fallback must not collapse to the token hash of an empty token list"
        );
    }

    #[test]
    fn prefix_hashes_stay_token_only_across_identity_changes() {
        let base = sample_artifact();
        let mut other = base.clone();
        other.model_name = "other/model".to_string();
        other.dtype = "I8".to_string();
        other.quantized = true;
        let base_tokens = base.tokens.as_deref().unwrap_or(&[]);
        let other_tokens = other.tokens.as_deref().unwrap_or(&[]);
        assert_eq!(prefix_hashes(base_tokens), prefix_hashes(other_tokens));
        assert_ne!(
            content_digest(&base, "file-sha"),
            content_digest(&other, "file-sha")
        );
    }
}
