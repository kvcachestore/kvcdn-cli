use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use serde::Deserialize;

use super::artifacts::{
    KVArtifact, QuantDtype, default_artifact_kind, parse_quant_dtype, read_meta,
};
use crate::local::certificate::read_certificate;
use crate::local::kv_quant::dequantize_tensor_with_offset;
use crate::local::lossless::{self, EncodedCache};
use crate::local::zstd_codec::{self, ZSTD_PAYLOAD_TENSOR};
use crate::models::KVCache;

pub fn load_kv<P: AsRef<Path>>(path: P, device: &Device) -> Result<(KVCache, KVArtifact)> {
    let path = path.as_ref();
    let mut data = candle_core::safetensors::load(path, device)?;

    // Prefer metadata sidecar; fall back to inference for legacy artifacts.
    let meta = read_meta(path)?;
    let storage_codec = read_certificate(path)?.and_then(|cert| cert.storage_codec);

    if let Some(payload) = data.get(ZSTD_PAYLOAD_TENSOR) {
        let codec = storage_codec
            .as_ref()
            .context("zstd artifact has no storage codec certificate")?;
        let compressed = payload.to_vec1::<u8>()?;
        let raw = zstd_codec::decode_bytes(&compressed, codec)?;
        data = candle_core::safetensors::load_buffer(&raw, device)?;
    }

    if data.contains_key("k_0_codec") {
        let encoded = EncodedCache::from_u8_tensors(&data)?;
        let codec = storage_codec.context("encoded artifact has no storage codec certificate")?;
        let decoded = lossless::decode_cache(&encoded, &codec)?;
        let layers = decoded
            .into_iter()
            .map(|(k, v)| Ok((k.to_device(device)?, v.to_device(device)?)))
            .collect::<Result<_>>()?;
        let artifact = meta.context("encoded artifact requires a JSON sidecar")?;
        return Ok((layers, artifact));
    }

    let quantized = meta
        .as_ref()
        .map(|m| m.quantized)
        .unwrap_or_else(|| data.contains_key("k_0_q") || data.contains_key("k_0_s"));
    // PRO-KV artifacts carry per-layer mean offsets (`k_{i}_o`); their presence
    // makes the artifact self-describing without a sidecar flag.
    let pro_kv = data.contains_key("k_0_o");

    let mut layers = Vec::new();
    if quantized {
        while let Some(k_q) = data.get(&format!("k_{}_q", layers.len())) {
            let idx = layers.len();
            let k_s = data
                .get(&format!("k_{idx}_s"))
                .ok_or_else(|| anyhow::anyhow!("missing k scale for layer {idx}"))?;
            let v_q = data
                .get(&format!("v_{idx}_q"))
                .ok_or_else(|| anyhow::anyhow!("missing v quant for layer {idx}"))?;
            let v_s = data
                .get(&format!("v_{idx}_s"))
                .ok_or_else(|| anyhow::anyhow!("missing v scale for layer {idx}"))?;

            let target_dtype = meta
                .as_ref()
                .map(|m| parse_quant_dtype(&m.dtype))
                .unwrap_or(Ok(QuantDtype::Float(DType::F16)))?;
            let dequant_dtype = match target_dtype {
                QuantDtype::Int8 => DType::F16,
                QuantDtype::Float(dt) => dt,
            };
            let (k_off, v_off) = if pro_kv {
                let k_off = data
                    .get(&format!("k_{idx}_o"))
                    .ok_or_else(|| anyhow::anyhow!("missing k offset for PRO-KV layer {idx}"))?;
                let v_off = data
                    .get(&format!("v_{idx}_o"))
                    .ok_or_else(|| anyhow::anyhow!("missing v offset for PRO-KV layer {idx}"))?;
                (Some(k_off), Some(v_off))
            } else {
                (None, None)
            };
            let k = dequantize_tensor_with_offset(k_s, k_q, dequant_dtype, k_off)?;
            let v = dequantize_tensor_with_offset(v_s, v_q, dequant_dtype, v_off)?;
            layers.push((k, v));
        }
    } else {
        while let Some(k) = data.get(&format!("k_{}", layers.len())) {
            let idx = layers.len();
            let v = data
                .get(&format!("v_{idx}"))
                .ok_or_else(|| anyhow::anyhow!("missing value tensor for layer {idx}"))?;
            layers.push((k.clone(), v.clone()));
        }
    }

    let num_layers = layers.len();
    if num_layers == 0 {
        anyhow::bail!("no KV tensors found in artifact");
    }

    if let Some(artifact) = meta {
        return Ok((layers, artifact));
    }

    let num_tokens = layers[0].0.dim(2)?;
    let dtype = format!("{:?}", layers[0].0.dtype());
    let nbytes = fs::metadata(path)?.len();

    Ok((
        layers,
        KVArtifact {
            phase: None,
            prefix_hashes: None,
            model_name: "unknown".to_string(),
            num_layers,
            num_tokens,
            dtype: dtype.clone(),
            storage_dtype: Some(dtype),
            nbytes,
            quantized: false,
            prompt: None,
            tokens: None,
            certificate: None,
            base_digest: None,
            artifact_kind: default_artifact_kind(),
        },
    ))
}

#[derive(Debug, Deserialize)]
struct HeaderTensorInfo {
    dtype: String,
    shape: Vec<usize>,
}

/// Determine the dtype string to report for a quantized artifact when only the
/// safetensors header is available. The header stores the quantized storage
/// dtype (U8/I8), not the original target dtype, so this is a best-effort
/// fallback used only when no JSON sidecar exists.
fn quant_header_dtype(header_dtype: &str) -> String {
    match header_dtype {
        "U8" => "U8".to_string(),
        "I8" => "I8".to_string(),
        _ => "I8".to_string(),
    }
}

/// Read only the safetensors header to infer artifact metadata without
/// loading any tensor data into memory or onto a device.
pub fn read_kv_metadata<P: AsRef<Path>>(path: P) -> Result<KVArtifact> {
    let path = path.as_ref();

    // Prefer the JSON sidecar if present; it carries the authoritative dtype
    // (especially important for quantized artifacts).
    if let Some(artifact) = read_meta(path)? {
        return Ok(artifact);
    }

    let mut file = File::open(path)?;

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;

    // Defensive bounds: a safetensors header should never be this large, and
    // malformed files should not be allowed to allocate unbounded memory.
    const MAX_HEADER_LEN: usize = 16 * 1024 * 1024;
    let file_len = file.metadata()?.len();
    let available = file_len.saturating_sub(8);
    if header_len > MAX_HEADER_LEN || header_len as u64 > available {
        anyhow::bail!("invalid safetensors header length: {header_len} (file size {file_len})");
    }

    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf)?;
    let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_buf)?;

    let mut tensors: HashMap<String, HeaderTensorInfo> = HashMap::new();
    for (key, value) in header {
        if key == "__metadata__" {
            continue;
        }
        let Some(obj) = value.as_object() else {
            continue;
        };
        if !(obj.contains_key("dtype")
            && obj.contains_key("shape")
            && obj.contains_key("data_offsets"))
        {
            continue;
        }
        let dtype = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let shape = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        tensors.insert(key, HeaderTensorInfo { dtype, shape });
    }

    let quantized = tensors.contains_key("k_0_q") || tensors.contains_key("k_0_s");
    let num_layers = if quantized {
        (0..)
            .take_while(|i| tensors.contains_key(&format!("k_{}_q", i)))
            .count()
    } else {
        (0..)
            .take_while(|i| tensors.contains_key(&format!("k_{}", i)))
            .count()
    };
    if num_layers == 0 {
        anyhow::bail!("no KV tensors found in artifact");
    }

    let first_key = if tensors.contains_key("k_0_q") {
        "k_0_q"
    } else {
        "k_0"
    };
    let first = tensors
        .get(first_key)
        .ok_or_else(|| anyhow::anyhow!("missing first KV tensor {}", first_key))?;

    let num_tokens = first
        .shape
        .get(2)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("unexpected KV tensor rank for {}", first_key))?;
    let dtype = if quantized {
        quant_header_dtype(&first.dtype)
    } else {
        first.dtype.clone()
    };
    let storage_dtype = if quantized {
        Some(first.dtype.clone())
    } else {
        None
    };
    let nbytes = file.metadata()?.len();

    Ok(KVArtifact {
        phase: None,
        prefix_hashes: None,
        model_name: "unknown".to_string(),
        num_layers,
        num_tokens,
        dtype,
        storage_dtype,
        nbytes,
        quantized,
        prompt: None,
        tokens: None,
        certificate: None,
        base_digest: None,
        artifact_kind: default_artifact_kind(),
    })
}
