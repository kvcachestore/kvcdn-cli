use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::Result;
use candle_core::{Device, Tensor};

use super::artifacts::{
    KVArtifact, QuantDtype, certificate_matches_artifact, default_artifact_kind,
    update_prompt_marker, write_meta,
};
use crate::local::certificate::read_certificate;
use crate::local::lossless::EncodedCache;
use crate::local::markers;
use crate::local::zstd_codec::ZSTD_PAYLOAD_TENSOR;
use crate::models::KVCache;

pub fn save_kv<P: AsRef<Path>>(cache: &KVCache, path: P, model_name: &str) -> Result<KVArtifact> {
    save_kv_with_meta(cache, path, model_name, None, None)
}

pub fn save_kv_with_meta<P: AsRef<Path>>(
    cache: &KVCache,
    path: P,
    model_name: &str,
    prompt: Option<String>,
    tokens: Option<Vec<u32>>,
) -> Result<KVArtifact> {
    if cache.is_empty() {
        anyhow::bail!("cannot save empty KV cache");
    }
    let num_layers = cache.len();
    let num_tokens = cache[0].0.dim(2)?;
    let dtype = format!("{:?}", cache[0].0.dtype());
    let storage_dtype = Some(dtype.clone());
    // Re-saving preserves a certificate only while it still describes this
    // artifact. Malformed sidecars surface as errors instead of being silently
    // overwritten.
    let stores_prompt =
        markers::from_options(prompt.as_deref(), tokens.as_deref(), None).prompt_stored;
    let mut existing_certificate = read_certificate(&path)?.filter(|certificate| {
        certificate_matches_artifact(
            certificate,
            model_name,
            &dtype,
            storage_dtype.as_deref(),
            false,
            num_layers,
        )
    });
    update_prompt_marker(&mut existing_certificate, stores_prompt);

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for (i, (k, v)) in cache.iter().enumerate() {
        tensors.insert(format!("k_{i}"), k.clone());
        tensors.insert(format!("v_{i}"), v.clone());
    }

    candle_core::safetensors::save(&tensors, &path)?;

    let nbytes = fs::metadata(&path)?.len();
    let artifact = KVArtifact {
        phase: None,
        model_name: model_name.to_string(),
        num_layers,
        num_tokens,
        dtype,
        storage_dtype,
        nbytes,
        quantized: false,
        prompt,
        tokens,
        prefix_hashes: None,
        certificate: existing_certificate,
        base_digest: None,
        artifact_kind: default_artifact_kind(),
    };
    write_meta(&path, &artifact)?;
    Ok(artifact)
}

/// Write raw KV tensor bytes only. Sidecar values are owned by the safe
/// transform write Module, which fills in derived fields once.
pub(crate) fn write_raw_tensors<P: AsRef<Path>>(cache: &KVCache, path: P) -> Result<()> {
    if cache.is_empty() {
        anyhow::bail!("cannot save empty KV cache");
    }
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for (i, (k, v)) in cache.iter().enumerate() {
        tensors.insert(format!("k_{i}"), k.clone());
        tensors.insert(format!("v_{i}"), v.clone());
    }
    candle_core::safetensors::save(&tensors, &path)?;
    Ok(())
}

/// Write quantized tensor bytes only, leaving sidecar values to the safe
/// transform write Module.
pub(crate) fn write_quantized_tensors<P: AsRef<Path>>(
    layers: &[(Tensor, Tensor, Tensor, Tensor)],
    path: P,
) -> Result<()> {
    if layers.is_empty() {
        anyhow::bail!("cannot save empty quantized KV cache");
    }
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for (i, (k_s, k_q, v_s, v_q)) in layers.iter().enumerate() {
        tensors.insert(format!("k_{i}_q"), k_q.clone());
        tensors.insert(format!("k_{i}_s"), k_s.clone());
        tensors.insert(format!("v_{i}_q"), v_q.clone());
        tensors.insert(format!("v_{i}_s"), v_s.clone());
    }
    candle_core::safetensors::save(&tensors, &path)?;
    Ok(())
}

/// Write PRO-KV quantized tensors: quantized values plus the per-layer mean
/// offsets that were subtracted before quantization. The offset tensors make
/// the artifact self-describing: any reader that sees `k_{i}_o` dequantizes
/// with the offset added back, exactly as it was removed.
pub(crate) fn write_pro_quantized_tensors<P: AsRef<Path>>(
    layers: &[(Tensor, Tensor, Tensor, Tensor)],
    offsets: &[(Tensor, Tensor)],
    path: P,
) -> Result<()> {
    if layers.is_empty() {
        anyhow::bail!("cannot save empty quantized KV cache");
    }
    if layers.len() != offsets.len() {
        anyhow::bail!(
            "layer/offset count mismatch: {} layers vs {} offsets",
            layers.len(),
            offsets.len()
        );
    }
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for (i, ((k_s, k_q, v_s, v_q), (k_o, v_o))) in layers.iter().zip(offsets.iter()).enumerate() {
        tensors.insert(format!("k_{i}_q"), k_q.clone());
        tensors.insert(format!("k_{i}_s"), k_s.clone());
        tensors.insert(format!("k_{i}_o"), k_o.clone());
        tensors.insert(format!("v_{i}_q"), v_q.clone());
        tensors.insert(format!("v_{i}_s"), v_s.clone());
        tensors.insert(format!("v_{i}_o"), v_o.clone());
    }
    candle_core::safetensors::save(&tensors, &path)?;
    Ok(())
}

/// Write losslessly encoded tensor bytes only, leaving sidecar values to the
/// safe transform write Module.
pub(crate) fn write_encoded_tensors<P: AsRef<Path>>(encoded: &EncodedCache, path: P) -> Result<()> {
    if encoded.layers.is_empty() {
        anyhow::bail!("cannot save an empty encoded KV cache");
    }
    let tensors = encoded.to_u8_tensors(&Device::Cpu)?;
    candle_core::safetensors::save(&tensors, path)?;
    Ok(())
}

/// Write a whole-artifact zstd payload as a single U8 safetensors tensor.
pub(crate) fn write_codec_payload_tensors<P: AsRef<Path>>(payload: &[u8], path: P) -> Result<()> {
    let tensor = Tensor::from_vec(payload.to_vec(), (payload.len(),), &Device::Cpu)?;
    let mut tensors = HashMap::new();
    tensors.insert(ZSTD_PAYLOAD_TENSOR.to_string(), tensor);
    candle_core::safetensors::save(&tensors, path)?;
    Ok(())
}

/// Write an already-transformed KV cache without rescaling, dequantizing, or
/// re-quantizing its tensors. The supplied sidecar metadata is written as-is.
///
/// Deltas use this path so that the stored tensors are exactly the tensor
/// differences that `delta::apply` will add back. An existing certificate must
/// never be silently carried onto transformed tensors, and a malformed
/// sidecar must block the write just as it does for the other save paths.
pub fn save_raw_kv<P: AsRef<Path>>(cache: &KVCache, path: P, artifact: &KVArtifact) -> Result<()> {
    if cache.is_empty() {
        anyhow::bail!("cannot save empty KV cache");
    }
    if read_certificate(&path)?.is_some() {
        anyhow::bail!(
            "refusing to overwrite an artifact with a certificate at {}",
            path.as_ref().display()
        );
    }
    // Raw writes bypass the marker-maintaining save paths. If the caller is
    // actually storing prompt text/token IDs, require a truthful provenance
    // marker; deliberately transformed deltas store no such data and stay
    // marker-false.
    if artifact.prompt.is_some() || artifact.tokens.is_some() {
        let provenance = artifact
            .certificate
            .as_ref()
            .and_then(|certificate| certificate.provenance.as_ref());
        let (prompt_stored, scrubbed) =
            markers::from_artifact(artifact, artifact.certificate.as_ref()).wire();
        if !prompt_stored
            || scrubbed
            || !provenance.is_some_and(|provenance| provenance.prompt_stored)
        {
            anyhow::bail!(
                "refusing to write prompt/token sidecar data without a matching provenance marker (prompt_stored=true, scrubbed=false) at {}",
                path.as_ref().display()
            );
        }
    }

    write_raw_tensors(cache, &path)?;
    write_meta(&path, artifact)
}

/// Save a KV cache that has already been split into per-layer quantized
/// tensors: each layer is `(k_scale, k_quant, v_scale, v_quant)`.
pub fn save_quantized_kv<P: AsRef<Path>>(
    layers: &[(Tensor, Tensor, Tensor, Tensor)],
    path: P,
    model_name: &str,
    target_dtype: QuantDtype,
) -> Result<KVArtifact> {
    save_quantized_kv_with_meta(layers, path, model_name, target_dtype, None, None)
}

pub fn save_quantized_kv_with_meta<P: AsRef<Path>>(
    layers: &[(Tensor, Tensor, Tensor, Tensor)],
    path: P,
    model_name: &str,
    target_dtype: QuantDtype,
    prompt: Option<String>,
    tokens: Option<Vec<u32>>,
) -> Result<KVArtifact> {
    if layers.is_empty() {
        anyhow::bail!("cannot save empty quantized KV cache");
    }
    let num_layers = layers.len();
    let num_tokens = layers[0].1.dim(2)?;
    let dtype = target_dtype.to_string();
    let storage_dtype = Some(format!("{:?}", layers[0].1.dtype()));
    let stores_prompt =
        markers::from_options(prompt.as_deref(), tokens.as_deref(), None).prompt_stored;
    let mut existing_certificate = read_certificate(&path)?.filter(|certificate| {
        certificate_matches_artifact(
            certificate,
            model_name,
            &dtype,
            storage_dtype.as_deref(),
            true,
            num_layers,
        )
    });
    update_prompt_marker(&mut existing_certificate, stores_prompt);

    write_quantized_tensors(layers, &path)?;

    let nbytes = fs::metadata(&path)?.len();
    let artifact = KVArtifact {
        phase: None,
        model_name: model_name.to_string(),
        num_layers,
        num_tokens,
        dtype,
        storage_dtype,
        nbytes,
        quantized: true,
        prompt,
        tokens,
        prefix_hashes: None,
        certificate: existing_certificate,
        base_digest: None,
        artifact_kind: default_artifact_kind(),
    };
    write_meta(&path, &artifact)?;
    Ok(artifact)
}
