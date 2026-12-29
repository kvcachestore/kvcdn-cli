use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use candle_core::DType;
use serde::{Deserialize, Serialize};

use crate::local::certificate::{Certificate, Provenance};
use crate::local::markers;

#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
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
#[non_exhaustive]
pub struct SidecarPrefixHashes {
    #[serde(default)]
    pub prefix_64: Option<String>,
    #[serde(default)]
    pub prefix_256: Option<String>,
    #[serde(default)]
    pub prefix_512: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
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
    /// Phase Attention compression and sparse decode settings, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<crate::models::PhaseAttentionMeta>,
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
pub(crate) fn certificate_matches_artifact(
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
pub(crate) fn update_prompt_marker(cert: &mut Option<Certificate>, stores_prompt: bool) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_metadata_roundtrips_and_legacy_defaults_to_none() {
        let legacy = r#"{
            "model_name": "m",
            "num_layers": 1,
            "num_tokens": 4,
            "dtype": "F32",
            "storage_dtype": "F32",
            "nbytes": 64,
            "quantized": false
        }"#;
        let parsed: KVArtifact = serde_json::from_str(legacy).expect("parse legacy sidecar");
        assert_eq!(parsed.phase, None);

        let mut with_phase = parsed;
        with_phase.artifact_kind = crate::models::PHASE_ARTIFACT_KIND.to_string();
        with_phase.phase = Some(crate::models::PhaseAttentionMeta {
            version: crate::models::PHASE_META_VERSION,
            original_num_tokens: 10,
            budget: 4,
            obs_window: 2,
            sinks: 1,
            pool_kernel: 3,
            positions_per_layer: vec![vec![0, 2, 8, 9]],
            sparse_decode: crate::models::SparseDecodeConfig {
                top_k: 4,
                recent_tail: 2,
                page_size: 4,
                head_dim_top_k: 8,
            },
        });
        let encoded = serde_json::to_string(&with_phase).expect("serialize sidecar");
        let decoded: KVArtifact = serde_json::from_str(&encoded).expect("deserialize sidecar");
        assert_eq!(decoded.phase, with_phase.phase);
        assert_eq!(decoded.artifact_kind, "phase-attn");
    }
}
