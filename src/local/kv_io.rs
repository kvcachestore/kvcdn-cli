use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::local::certificate::{Certificate, Provenance, read_certificate};
use crate::local::lossless::{self, EncodedCache};
use crate::local::markers;
use crate::local::zstd_codec::{self, ZSTD_PAYLOAD_TENSOR};
use crate::models::KVCache;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QuantDtype {
    Float(DType),
    Int8,
}

impl QuantDtype {
    fn as_str(&self) -> &'static str {
        match self {
            QuantDtype::Float(DType::F16) => "F16",
            QuantDtype::Float(DType::F32) => "F32",
            QuantDtype::Float(DType::BF16) => "BF16",
            QuantDtype::Float(DType::F8E4M3) => "FP8",
            QuantDtype::Int8 => "I8",
            QuantDtype::Float(other) => panic!("unexpected QuantDtype float variant: {other:?}"),
        }
    }
}

impl Serialize for QuantDtype {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for QuantDtype {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        parse_quant_dtype(&s).map_err(serde::de::Error::custom)
    }
}

impl std::fmt::Display for QuantDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl FromStr for QuantDtype {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "F16" => Ok(QuantDtype::Float(DType::F16)),
            "F32" => Ok(QuantDtype::Float(DType::F32)),
            "BF16" => Ok(QuantDtype::Float(DType::BF16)),
            "FP8" | "F8" | "F8E4M3" => Ok(QuantDtype::Float(DType::F8E4M3)),
            "I8" => Ok(QuantDtype::Int8),
            "U8" | "I4" | "U4" => anyhow::bail!(
                "{s} is not supported as a target dtype; supported targets are F16, F32, BF16, FP8, and I8"
            ),
            "FP4" | "F4" => anyhow::bail!(
                "{s} is not supported: candle-core 0.10 does not implement to_dtype(F4); implement custom 4-bit quantization to enable it"
            ),
            "FP1" => anyhow::bail!(
                "{s} is not supported: there is no standard 1-bit floating-point dtype; use a custom 1-bit/sign quantization instead"
            ),
            other => anyhow::bail!("unsupported target dtype for quantized artifact: {other}"),
        }
    }
}

pub fn parse_quant_dtype(s: &str) -> Result<QuantDtype> {
    s.parse::<QuantDtype>()
}

/// Default kind recorded in sidecars. Kept as a function so serde can fill in
/// this field when reading sidecars written before artifact kinds existed.
pub fn default_artifact_kind() -> String {
    "artifact".to_string()
}

/// Token-ID prefix fingerprints kept in the sidecar after scrubbing removes
/// the raw token IDs. They let a scrubbed artifact stay discoverable through
/// hosted prefix search without republishing the prompt tokens.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarPrefixHashes {
    #[serde(default)]
    pub prefix_64: Option<String>,
    #[serde(default)]
    pub prefix_256: Option<String>,
    #[serde(default)]
    pub prefix_512: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct KVArtifact {
    pub model_name: String,
    pub num_layers: usize,
    pub num_tokens: usize,
    pub dtype: String,
    pub storage_dtype: Option<String>,
    pub nbytes: u64,
    pub quantized: bool,
    /// Original prompt text that produced this KV cache, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Token IDs of the original prompt, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<u32>>,
    /// Prefix fingerprints derived from the token IDs. Populated by `scrub`
    /// so a public, scrubbed artifact remains prefix-searchable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hashes: Option<SidecarPrefixHashes>,
    /// Optional versioned compatibility certificate.
    #[serde(default)]
    pub certificate: Option<Certificate>,
    /// SHA-256 of the exact base artifact file this delta was derived from.
    /// Absent for ordinary artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_digest: Option<String>,
    /// Kind of artifact: `"artifact"` (default), `"delta"`, etc. Older
    /// sidecars deserialize as ordinary artifacts.
    #[serde(default = "default_artifact_kind")]
    pub artifact_kind: String,
}

impl KVArtifact {
    pub(crate) fn meta_path<P: AsRef<Path>>(path: P) -> PathBuf {
        let mut p = path.as_ref().as_os_str().to_owned();
        p.push(".json");
        PathBuf::from(p)
    }
}

pub(crate) fn write_meta<P: AsRef<Path>>(path: P, artifact: &KVArtifact) -> Result<()> {
    let meta_path = KVArtifact::meta_path(&path);
    let bytes = serde_json::to_vec_pretty(artifact)?;
    fs::write(&meta_path, bytes).with_context(|| format!("writing {}", meta_path.display()))?;
    Ok(())
}

pub(crate) fn read_meta<P: AsRef<Path>>(path: P) -> Result<Option<KVArtifact>> {
    let meta_path = KVArtifact::meta_path(&path);
    if !meta_path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&meta_path)
        .with_context(|| format!("reading {}", meta_path.display()))?;
    let artifact: KVArtifact =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", meta_path.display()))?;
    Ok(Some(artifact))
}

/// A previous certificate is only still valid if it describes the artifact
/// about to be written. Otherwise it must be dropped rather than carried over
/// as contradictory metadata.
fn certificate_matches_artifact(
    certificate: &Certificate,
    model_name: &str,
    dtype: &str,
    storage_dtype: Option<&str>,
    quantized: bool,
    num_layers: usize,
) -> bool {
    certificate.model_name == model_name
        && certificate.dtype == dtype
        && certificate.storage_dtype.as_deref() == storage_dtype
        && certificate.quantized == quantized
        && certificate.storage_codec.is_none()
        && certificate.kv_layout.num_layers == num_layers
}

/// Keep the preserved certificate's prompt marker in sync with the sidecar
/// being written. Re-saving stored text makes a previously scrubbed artifact
/// unscrubbed again; re-saving without text clears the marker. A legacy
/// certificate with no provenance gets one when text is being stored, so a
/// stored prompt is never silently left unmarked.
fn update_prompt_marker(cert: &mut Option<Certificate>, stores_prompt: bool) {
    let Some(cert) = cert.as_mut() else {
        return;
    };
    if cert.provenance.is_none() {
        if !stores_prompt {
            return;
        }
        cert.provenance = Some(Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored: false,
            scrubbed: false,
        });
    }
    let provenance = cert.provenance.as_mut().expect("provenance initialised");
    // Use the one shared derivation so writers cannot disagree about what
    // "stored" means. Here the observed state is exactly what we are writing.
    let (prompt_stored, _) = markers::observed(stores_prompt, stores_prompt, None).wire();
    provenance.prompt_stored = prompt_stored;
    if stores_prompt {
        provenance.scrubbed = false;
    }
}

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

fn dequantize_tensor(scale: &Tensor, q: &Tensor, target_dtype: DType) -> Result<Tensor> {
    let centered = (q.to_dtype(DType::F32)? - 128.0f64)?;
    let x = (centered.broadcast_mul(scale)? / 127.0f64)?;
    Ok(x.to_dtype(target_dtype)?)
}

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
            let k = dequantize_tensor(k_s, k_q, dequant_dtype)?;
            let v = dequantize_tensor(v_s, v_q, dequant_dtype)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn make_cache(layers: usize, tokens: usize) -> KVCache {
        let dev = Device::Cpu;
        (0..layers)
            .map(|_| {
                let k = Tensor::zeros((1, 4, tokens, 16), DType::F16, &dev).unwrap();
                let v = Tensor::zeros((1, 4, tokens, 16), DType::F16, &dev).unwrap();
                (k, v)
            })
            .collect()
    }

    #[test]
    fn save_and_load_kv_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("artifact.safetensors");
        let cache = make_cache(3, 17);
        let saved = save_kv(&cache, &path, "test-model")?;
        assert_eq!(saved.num_layers, 3);
        assert_eq!(saved.num_tokens, 17);
        assert_eq!(saved.dtype, "F16");
        assert!(!saved.quantized);
        assert!(path.with_extension("safetensors.json").exists());

        let (loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(loaded.len(), 3);
        assert_eq!(artifact.model_name, "test-model");
        assert_eq!(artifact.num_layers, 3);
        assert_eq!(artifact.num_tokens, 17);
        assert_eq!(artifact.dtype, "F16");
        assert!(!artifact.quantized);

        let header_meta = read_kv_metadata(&path)?;
        assert_eq!(header_meta, artifact);
        Ok(())
    }

    #[test]
    fn save_and_load_quantized_kv_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q_artifact.safetensors");
        let cache = make_cache(2, 11);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let saved = save_quantized_kv(&quantized, &path, "q-model", QuantDtype::Float(DType::F16))?;
        assert_eq!(saved.num_layers, 2);
        assert_eq!(saved.num_tokens, 11);
        assert_eq!(saved.dtype, "F16");
        assert!(saved.quantized);

        let (loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(loaded.len(), 2);
        assert_eq!(artifact.model_name, "q-model");
        assert_eq!(artifact.dtype, "F16");
        assert!(artifact.quantized);

        let header_meta = read_kv_metadata(&path)?;
        assert_eq!(header_meta, artifact);
        Ok(())
    }

    #[test]
    fn read_kv_metadata_header_fallback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy.safetensors");
        let cache = make_cache(4, 23);
        candle_core::safetensors::save(
            &cache
                .iter()
                .enumerate()
                .flat_map(|(i, (k, v))| {
                    [(format!("k_{i}"), k.clone()), (format!("v_{i}"), v.clone())]
                })
                .collect::<HashMap<String, Tensor>>(),
            &path,
        )?;

        let meta = read_kv_metadata(&path)?;
        assert_eq!(meta.num_layers, 4);
        assert_eq!(meta.num_tokens, 23);
        assert_eq!(meta.dtype, "F16");
        assert!(!meta.quantized);
        Ok(())
    }

    #[test]
    fn read_kv_metadata_quantized_header_fallback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy_q.safetensors");
        let cache = make_cache(2, 7);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let tensors: HashMap<String, Tensor> = quantized
            .iter()
            .enumerate()
            .flat_map(|(i, (k_s, k_q, v_s, v_q))| {
                [
                    (format!("k_{i}_q"), k_q.clone()),
                    (format!("k_{i}_s"), k_s.clone()),
                    (format!("v_{i}_q"), v_q.clone()),
                    (format!("v_{i}_s"), v_s.clone()),
                ]
            })
            .collect();
        candle_core::safetensors::save(&tensors, &path)?;

        let meta = read_kv_metadata(&path)?;
        assert_eq!(meta.num_layers, 2);
        assert_eq!(meta.num_tokens, 7);
        assert!(meta.quantized);
        // Without a sidecar the header only knows the quantized storage dtype.
        assert_eq!(meta.dtype, "U8");
        Ok(())
    }

    #[test]
    fn parse_quant_dtype_accepts_float_targets() {
        assert_eq!(
            parse_quant_dtype("F16").unwrap(),
            QuantDtype::Float(DType::F16)
        );
        assert_eq!(
            parse_quant_dtype("F32").unwrap(),
            QuantDtype::Float(DType::F32)
        );
        assert_eq!(
            parse_quant_dtype("BF16").unwrap(),
            QuantDtype::Float(DType::BF16)
        );
        assert_eq!(
            parse_quant_dtype("FP8").unwrap(),
            QuantDtype::Float(DType::F8E4M3)
        );
        assert_eq!(
            parse_quant_dtype("F8").unwrap(),
            QuantDtype::Float(DType::F8E4M3)
        );
        assert_eq!(
            parse_quant_dtype("F8E4M3").unwrap(),
            QuantDtype::Float(DType::F8E4M3)
        );
    }

    #[test]
    fn parse_quant_dtype_rejects_unsupported_targets() {
        for unsupported in ["U8", "I4", "U4", "FP4", "F4", "FP1"] {
            let err = parse_quant_dtype(unsupported).unwrap_err().to_string();
            assert!(
                err.contains("not supported"),
                "expected unsupported error for {unsupported}, got: {err}"
            );
        }
    }

    #[test]
    fn parse_dtype_accepts_i8_storage() {
        assert_eq!(parse_quant_dtype("I8").unwrap(), QuantDtype::Int8);
    }

    #[test]
    fn save_and_load_int8_quantized_kv() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q_i8.safetensors");
        let cache = make_cache(2, 11);
        let quantized = crate::local::kv_quant::quantize_kv(&cache)?;
        let saved = save_quantized_kv(&quantized, &path, "q-model", QuantDtype::Int8)?;
        assert_eq!(saved.dtype, "I8");
        assert_eq!(saved.storage_dtype.as_deref(), Some("U8"));
        assert!(saved.quantized);

        let (loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(loaded.len(), 2);
        assert_eq!(artifact.dtype, "I8");
        assert_eq!(artifact.storage_dtype.as_deref(), Some("U8"));
        assert!(artifact.quantized);
        Ok(())
    }

    #[test]
    fn legacy_sidecar_defaults_to_ordinary_artifact_kind() -> Result<()> {
        let legacy = r#"{
            "model_name": "legacy-model",
            "num_layers": 1,
            "num_tokens": 4,
            "dtype": "F16",
            "storage_dtype": "F16",
            "nbytes": 100,
            "quantized": false
        }"#;
        let artifact: KVArtifact = serde_json::from_str(legacy)?;
        assert_eq!(artifact.artifact_kind, "artifact");
        assert_eq!(artifact.base_digest, None);
        Ok(())
    }

    #[test]
    fn save_raw_kv_writes_supplied_metadata_and_refuses_certified_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("raw.kv");
        let cache = make_cache(2, 5);
        let mut artifact = save_kv(&cache, &path, "test-model")?;
        artifact.model_name = "supplied-model".to_string();
        artifact.artifact_kind = "delta".to_string();

        save_raw_kv(&cache, &path, &artifact)?;
        assert_eq!(read_meta(&path)?, Some(artifact.clone()));

        let cert = Certificate::from_layers(&cache, "test-model", "F16", Some("F16"), false)?;
        crate::local::certificate::write_certificate(&path, &cert)?;
        let err = save_raw_kv(&cache, &path, &artifact)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("certificate"),
            "certified paths must be protected, got: {err}"
        );

        let err = save_raw_kv(&Vec::new(), dir.path().join("empty.kv"), &artifact)
            .unwrap_err()
            .to_string();
        assert!(err.contains("empty"), "unexpected error: {err}");
        Ok(())
    }

    #[test]
    fn resave_updates_prompt_marker_on_preserved_certificate() -> Result<()> {
        use crate::local::certificate::{
            CERTIFICATE_SCHEMA, KvLayout, Provenance, Verification, write_certificate,
        };

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("marker.kv");
        let cache = make_cache(1, 3);
        let cert = Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: 1,
                num_kv_heads: 4,
                head_dim: 16,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            storage_codec: None,
            verification: Some(Verification::token_exact(3, true)),
            provenance: Some(Provenance {
                source: None,
                license: None,
                transform_chain: vec!["verify".to_string()],
                prompt_stored: true,
                scrubbed: true,
            }),
        };
        save_kv(&cache, &path, "test-model")?;
        write_certificate(&path, &cert)?;

        let with_text = save_kv_with_meta(
            &cache,
            &path,
            "test-model",
            Some("prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        let provenance = with_text
            .certificate
            .as_ref()
            .and_then(|c| c.provenance.as_ref())
            .expect("preserved provenance");
        assert!(provenance.prompt_stored);
        assert!(!provenance.scrubbed, "storing text reopens the scrub flag");

        let without_text = save_kv_with_meta(&cache, &path, "test-model", None, None)?;
        let provenance = without_text
            .certificate
            .as_ref()
            .and_then(|c| c.provenance.as_ref())
            .expect("preserved provenance");
        assert!(!provenance.prompt_stored);
        Ok(())
    }

    #[test]
    fn resave_with_prompt_creates_provenance_on_legacy_certificate() -> Result<()> {
        use crate::local::certificate::{CERTIFICATE_SCHEMA, KvLayout, write_certificate};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy_cert.kv");
        let cache = make_cache(1, 3);
        let legacy = Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: 1,
                num_kv_heads: 4,
                head_dim: 16,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            storage_codec: None,
            verification: Some(crate::local::certificate::Verification::token_exact(
                3, true,
            )),
            provenance: None,
        };
        save_kv(&cache, &path, "test-model")?;
        write_certificate(&path, &legacy)?;

        let saved = save_kv_with_meta(
            &cache,
            &path,
            "test-model",
            Some("prompt".to_string()),
            Some(vec![1, 2, 3]),
        )?;
        let provenance = saved
            .certificate
            .as_ref()
            .and_then(|cert| cert.provenance.as_ref())
            .expect("provenance created for stored prompt");
        assert!(provenance.prompt_stored);
        assert!(!provenance.scrubbed);
        assert!(provenance.transform_chain.is_empty());
        Ok(())
    }

    #[test]
    fn save_raw_kv_fails_closed_on_prompt_data_without_matching_marker() -> Result<()> {
        use crate::local::certificate::Provenance;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("raw.kv");
        let cache = make_cache(1, 3);
        save_kv(&cache, &path, "test-model")?;
        let mut artifact = read_meta(&path)?.expect("sidecar");
        artifact.prompt = Some("stored prompt".to_string());
        artifact.tokens = Some(vec![1, 2, 3]);
        artifact.certificate = Some(Certificate::from_layers(
            &cache,
            "test-model",
            "F16",
            Some("F16"),
            false,
        )?);

        let err = save_raw_kv(&cache, &path, &artifact)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("provenance marker"),
            "expected marker error, got: {err}"
        );

        let mut cert = artifact.certificate.clone().expect("certificate");
        cert.provenance = Some(Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored: true,
            scrubbed: false,
        });
        artifact.certificate = Some(cert);
        save_raw_kv(&cache, &path, &artifact)?;
        assert_eq!(read_meta(&path)?, Some(artifact));
        Ok(())
    }

    #[test]
    fn save_and_load_kv_with_prompt_and_tokens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("artifact.kv");
        let cache = make_cache(2, 5);
        let prompt = "hello world".to_string();
        let tokens = vec![1u32, 2, 3, 4, 5];
        let saved = save_kv_with_meta(
            &cache,
            &path,
            "test-model",
            Some(prompt.clone()),
            Some(tokens.clone()),
        )?;
        assert_eq!(saved.prompt, Some(prompt));
        assert_eq!(saved.tokens, Some(tokens));

        let (_loaded, artifact) = load_kv(&path, &Device::Cpu)?;
        assert_eq!(artifact.prompt, Some("hello world".to_string()));
        assert_eq!(artifact.tokens, Some(vec![1, 2, 3, 4, 5]));
        Ok(())
    }
}
