use crate::hosted::api::ArtifactMeta;
use crate::hosted::truth::token_exact_passes;

/// Shared human-readable verification status for hosted artifact listings.
pub(crate) fn verification_status(artifact: &ArtifactMeta) -> &'static str {
    let Some(certificate) = artifact.certificate.as_ref() else {
        return "no cert";
    };
    if token_exact_passes(Some(certificate), artifact.num_tokens) {
        "verified"
    } else {
        "unverified"
    }
}

#[cfg(test)]
mod tests {
    use super::verification_status;
    use crate::hosted::api::ArtifactMeta;

    fn artifact(certificate: Option<serde_json::Value>) -> ArtifactMeta {
        let mut value = serde_json::json!({
            "id": "a1",
            "model_name": "m",
            "num_tokens": 16,
            "visibility": "private"
        });
        if let Some(certificate) = certificate {
            value["certificate"] = certificate;
        }
        serde_json::from_value(value).unwrap()
    }

    fn base_certificate() -> serde_json::Value {
        serde_json::json!({
            "schema": 1,
            "model_name": "m",
            "kv_layout": {"num_layers": 1, "num_kv_heads": 4, "head_dim": 8},
            "dtype": "F16",
            "quantized": false
        })
    }

    #[test]
    fn verification_status_reflects_certificate_evidence() {
        let mut verified = base_certificate();
        verified["verification"] = serde_json::json!({
            "method": "token_exact", "passed": true,
            "tokens": 16, "max_abs_logit_delta": 0.0
        });
        assert_eq!(verification_status(&artifact(Some(verified))), "verified");

        let mut unverified = base_certificate();
        unverified["verification"] = serde_json::json!({
            "method": "token_exact", "passed": false,
            "tokens": 16, "max_abs_logit_delta": 0.0
        });
        assert_eq!(
            verification_status(&artifact(Some(unverified))),
            "unverified"
        );

        // A certificate without a verification field is not verified evidence.
        assert_eq!(
            verification_status(&artifact(Some(base_certificate()))),
            "unverified"
        );
        assert_eq!(verification_status(&artifact(None)), "no cert");
    }

    #[test]
    fn verification_status_rejects_forged_and_inconsistent_certificates() {
        let forgeries = [
            serde_json::json!({"method": "prefix-match", "passed": true, "tokens": 16, "max_abs_logit_delta": 0.0}),
            serde_json::json!({"method": "token_exact", "passed": true, "tokens": 16, "max_abs_logit_delta": 2.5}),
            serde_json::json!({"method": "token_exact", "passed": true, "tokens": 0, "max_abs_logit_delta": 0.0}),
            serde_json::json!({"method": "token_exact", "passed": true, "tokens": 32, "max_abs_logit_delta": 0.0}),
        ];
        for verification in forgeries {
            let mut certificate = base_certificate();
            certificate["schema"] = serde_json::json!(1);
            certificate["verification"] = verification.clone();
            assert_eq!(
                verification_status(&artifact(Some(certificate))),
                "unverified",
                "forged claim was accepted: {verification}"
            );
        }

        // A shorter count is a genuine continuation comparison, not a forgery.
        let mut partial = base_certificate();
        partial["schema"] = serde_json::json!(1);
        partial["verification"] = serde_json::json!({
            "method": "token_exact", "passed": true,
            "tokens": 8, "max_abs_logit_delta": 0.0
        });
        assert_eq!(verification_status(&artifact(Some(partial))), "verified");

        let mut future_schema = base_certificate();
        future_schema["schema"] = serde_json::json!(2);
        future_schema["verification"] = serde_json::json!({
            "method": "token_exact", "passed": true,
            "tokens": 16, "max_abs_logit_delta": 0.0
        });
        assert_eq!(
            verification_status(&artifact(Some(future_schema))),
            "unverified"
        );
    }
}
