//! Marker truth Module. One owner of observed sidecar -> provenance marker ->
//! Portal wire values for stored prompt text and token IDs.

use crate::local::certificate::{Certificate, Provenance};
use crate::local::kv_io::KVArtifact;

/// Effective marker state. `prompt_stored` is historical as well as current;
/// `scrubbed` is only true when no prompt material is observed now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptMarkers {
    pub prompt_stored: bool,
    pub scrubbed: bool,
}

impl PromptMarkers {
    /// The two values carried on the Portal Seam as upload metadata.
    pub fn wire(self) -> (bool, bool) {
        (self.prompt_stored, self.scrubbed)
    }
}

/// Presence wins: `Some(vec![])` counts as stored prompt data, exactly like a
/// non-empty token list. A self-reported `scrubbed` marker never hides data
/// that is physically present in the sidecar.
pub fn observed(
    has_prompt: bool,
    has_tokens: bool,
    provenance: Option<&Provenance>,
) -> PromptMarkers {
    let stored_now = has_prompt || has_tokens;
    PromptMarkers {
        prompt_stored: stored_now || provenance.is_some_and(|marker| marker.prompt_stored),
        scrubbed: !stored_now && provenance.is_some_and(|marker| marker.scrubbed),
    }
}

/// Derive markers from optional sidecar values. Empty vectors are present.
pub fn from_options(
    prompt: Option<&str>,
    tokens: Option<&[u32]>,
    provenance: Option<&Provenance>,
) -> PromptMarkers {
    observed(prompt.is_some(), tokens.is_some(), provenance)
}

/// Derive markers from an Artifact and its certificate.
pub fn from_artifact(artifact: &KVArtifact, certificate: Option<&Certificate>) -> PromptMarkers {
    from_options(
        artifact.prompt.as_deref(),
        artifact.tokens.as_deref(),
        certificate.and_then(|certificate| certificate.provenance.as_ref()),
    )
}

/// Wire values for the Portal upload Adapter.
pub fn portal_wire(artifact: &KVArtifact, certificate: Option<&Certificate>) -> (bool, bool) {
    from_artifact(artifact, certificate).wire()
}

#[cfg(test)]
mod tests {
    use super::{observed, portal_wire};
    use crate::local::certificate::{
        CERTIFICATE_SCHEMA, Certificate, KvLayout, Provenance, write_certificate,
    };
    use crate::local::kv_io::{self, KVArtifact};
    use candle_core::{DType, Device, Tensor};

    fn marker(prompt_stored: bool, scrubbed: bool) -> Provenance {
        Provenance {
            source: None,
            license: None,
            transform_chain: Vec::new(),
            prompt_stored,
            scrubbed,
        }
    }

    fn artifact_with_tokens(tokens: Option<Vec<u32>>, prompt: Option<String>) -> KVArtifact {
        KVArtifact {
            phase: None,
            prefix_hashes: None,
            model_name: "test-model".to_string(),
            num_layers: 1,
            num_tokens: tokens.as_ref().map_or(0, Vec::len),
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            nbytes: 1,
            quantized: false,
            prompt,
            tokens,
            certificate: None,
            base_digest: None,
            artifact_kind: kv_io::default_artifact_kind(),
        }
    }

    #[test]
    fn empty_token_vector_counts_as_stored_prompt_data() {
        assert_eq!(observed(false, true, None).wire(), (true, false));
        let artifact = artifact_with_tokens(Some(Vec::new()), None);
        assert_eq!(portal_wire(&artifact, None), (true, false));
    }

    #[test]
    fn observed_data_overrides_a_forged_scrubbed_marker() {
        let forged = marker(true, true);
        assert_eq!(observed(true, false, Some(&forged)).wire(), (true, false));
        assert_eq!(observed(false, true, Some(&forged)).wire(), (true, false));
        let artifact = artifact_with_tokens(Some(vec![7]), Some("secret".to_string()));
        assert_eq!(portal_wire(&artifact, None), (true, false));
    }

    #[test]
    fn marker_only_scrubbed_state_is_preserved() {
        let scrubbed = marker(true, true);
        assert_eq!(observed(false, false, Some(&scrubbed)).wire(), (true, true));
        assert_eq!(observed(false, false, None).wire(), (false, false));
    }

    #[test]
    fn portal_wire_reads_a_real_sidecar_with_stale_scrubbed_marker() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stale.kv");
        let device = Device::Cpu;
        let cache = vec![(
            Tensor::zeros((1, 2, 1, 8), DType::F16, &device).unwrap(),
            Tensor::zeros((1, 2, 1, 8), DType::F16, &device).unwrap(),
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
            storage_dtype: None,
            quantized: false,
            storage_codec: None,
            verification: None,
            provenance: Some(marker(true, true)),
        };
        write_certificate(&path, &cert).unwrap();

        let artifact = kv_io::read_kv_metadata(&path).unwrap();
        let certificate = crate::local::certificate::read_certificate(&path).unwrap();
        assert_eq!(
            portal_wire(&artifact, certificate.as_ref()),
            (true, false),
            "stored empty token IDs must defeat a stale scrubbed marker"
        );
    }

    #[test]
    fn delta_artifact_stays_marker_false() {
        let mut artifact = artifact_with_tokens(None, None);
        artifact.artifact_kind = "delta".to_string();
        artifact.certificate = Some(Certificate {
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
            storage_dtype: None,
            quantized: false,
            storage_codec: None,
            verification: None,
            provenance: Some(marker(false, false)),
        });
        let certificate = artifact.certificate.clone();
        assert_eq!(portal_wire(&artifact, certificate.as_ref()), (false, false));
    }
}
