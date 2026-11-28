//! Verification truth Module. One owner of the decision that a certificate
//! carries token-exact evidence for the Artifact it describes.

use crate::local::certificate::{CERTIFICATE_SCHEMA, Certificate, Verification};

/// Only a strict `token_exact` claim for this exact Artifact counts as
/// verification. Prefix matches, mappings, deltas, logit deltas, future
/// schemas, and claims exceeding the Artifact's token count are never evidence.
/// A smaller count is valid: verify/quant record the compared continuation
/// length, not the Artifact's full token count.
pub(crate) fn token_exact_passes(
    certificate: Option<&Certificate>,
    artifact_tokens: usize,
) -> bool {
    let Some(certificate) = certificate else {
        return false;
    };
    certificate.schema == CERTIFICATE_SCHEMA
        && certificate
            .verification
            .as_ref()
            .is_some_and(|claim| strict_claim(claim, artifact_tokens))
}

fn strict_claim(claim: &Verification, artifact_tokens: usize) -> bool {
    claim.method == "token_exact"
        && claim.passed
        && claim.tokens > 0
        && claim.tokens <= artifact_tokens
        && claim.max_abs_logit_delta == 0.0
}

/// The certificate sent to the Portal never carries a claim this Module will
/// not honor. Identity and provenance fields are forwarded unchanged.
pub(crate) fn forwarded_certificate(
    certificate: Option<&Certificate>,
    artifact_tokens: usize,
) -> Option<Certificate> {
    let mut forwarded = certificate?.clone();
    if !token_exact_passes(Some(&forwarded), artifact_tokens) {
        forwarded.verification = None;
    }
    Some(forwarded)
}

#[cfg(test)]
mod tests {
    use super::{forwarded_certificate, token_exact_passes};
    use crate::local::certificate::{CERTIFICATE_SCHEMA, Certificate, KvLayout, Verification};

    fn certificate(schema: u8, verification: Verification) -> Certificate {
        Certificate {
            schema,
            model_name: "m".to_string(),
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
            verification: Some(verification),
            provenance: None,
        }
    }

    #[test]
    fn strict_token_exact_certificate_is_verified() {
        let cert = certificate(CERTIFICATE_SCHEMA, Verification::token_exact(16, true));
        assert!(token_exact_passes(Some(&cert), 16));
    }

    #[test]
    fn forged_certificate_is_not_verified() {
        let forged = Verification {
            method: "token_exact".to_string(),
            passed: true,
            tokens: 16,
            max_abs_logit_delta: 1.0,
        };
        assert!(!token_exact_passes(
            Some(&certificate(CERTIFICATE_SCHEMA, forged)),
            16
        ));
    }

    #[test]
    fn future_schema_certificate_is_not_verified() {
        let cert = certificate(CERTIFICATE_SCHEMA + 1, Verification::token_exact(16, true));
        assert!(!token_exact_passes(Some(&cert), 16));
    }

    #[test]
    fn wrong_method_certificate_is_not_verified() {
        let cert = certificate(
            CERTIFICATE_SCHEMA,
            Verification {
                method: "prefix-match".to_string(),
                ..Verification::token_exact(16, true)
            },
        );
        assert!(!token_exact_passes(Some(&cert), 16));
    }

    #[test]
    fn zero_token_claim_is_not_verified() {
        let cert = certificate(CERTIFICATE_SCHEMA, Verification::token_exact(0, true));
        assert!(!token_exact_passes(Some(&cert), 0));
    }

    #[test]
    fn token_count_must_be_within_the_artifact() {
        let cert = certificate(CERTIFICATE_SCHEMA, Verification::token_exact(16, true));
        assert!(!token_exact_passes(Some(&cert), 15));
        // verify/quant record the compared continuation length, which may be
        // shorter than the Artifact's full token count.
        assert!(token_exact_passes(Some(&cert), 17));
    }

    #[test]
    fn certificate_without_verification_is_not_verified() {
        let mut cert = certificate(CERTIFICATE_SCHEMA, Verification::token_exact(16, true));
        cert.verification = None;
        assert!(!token_exact_passes(Some(&cert), 16));
        assert!(!token_exact_passes(None, 16));
    }

    #[test]
    fn forwarded_certificate_drops_non_token_exact_claims() {
        let forged = Verification {
            method: "prefix-match".to_string(),
            ..Verification::token_exact(16, true)
        };
        let cert = certificate(CERTIFICATE_SCHEMA, forged);
        let forwarded = forwarded_certificate(Some(&cert), 16).expect("forwarded certificate");
        assert_eq!(forwarded.verification, None);
        assert_eq!(forwarded.model_name, cert.model_name);

        let valid = certificate(CERTIFICATE_SCHEMA, Verification::token_exact(16, true));
        let forwarded = forwarded_certificate(Some(&valid), 16).expect("forwarded certificate");
        assert_eq!(
            forwarded.verification,
            Some(Verification::token_exact(16, true))
        );

        let partial = certificate(CERTIFICATE_SCHEMA, Verification::token_exact(16, true));
        let forwarded = forwarded_certificate(Some(&partial), 128).expect("forwarded certificate");
        assert_eq!(
            forwarded.verification,
            Some(Verification::token_exact(16, true))
        );
    }
}
