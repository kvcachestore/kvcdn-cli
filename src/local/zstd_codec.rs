//! Whole-artifact zstd baseline for lossless KV compression.

use std::path::Path;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::local::lossless::StorageCodec;

pub const ZSTD_CODEC_NAME: &str = "zstd-safetensors";
pub const ZSTD_CODEC_VERSION: u8 = 1;
pub const ZSTD_PAYLOAD_TENSOR: &str = "codec_payload";
const ZSTD_LEVEL: i32 = 3;

pub fn encode_bytes(raw: &[u8], dtype: &str) -> Result<(Vec<u8>, StorageCodec)> {
    let compressed = zstd::encode_all(raw, ZSTD_LEVEL)?;
    let codec = StorageCodec {
        name: ZSTD_CODEC_NAME.to_string(),
        version: ZSTD_CODEC_VERSION,
        dtype: dtype.to_string(),
        codebook_digest: digest(&compressed),
    };
    Ok((compressed, codec))
}

pub fn encode_file(path: &Path, dtype: &str) -> Result<(Vec<u8>, StorageCodec)> {
    let raw = std::fs::read(path)
        .with_context(|| format!("reading artifact bytes from {}", path.display()))?;
    encode_bytes(&raw, dtype)
}

pub fn decode_bytes(payload: &[u8], codec: &StorageCodec) -> Result<Vec<u8>> {
    if codec.name != ZSTD_CODEC_NAME {
        bail!("unsupported storage codec {}", codec.name);
    }
    if codec.version != ZSTD_CODEC_VERSION {
        bail!(
            "unsupported zstd codec version {} (expected {})",
            codec.version,
            ZSTD_CODEC_VERSION
        );
    }
    let actual = digest(payload);
    if actual != codec.codebook_digest {
        bail!(
            "zstd payload digest mismatch: expected {}, got {actual}",
            codec.codebook_digest
        );
    }
    Ok(zstd::decode_all(payload)?)
}

fn digest(payload: &[u8]) -> String {
    hex::encode(Sha256::digest(payload))
}
