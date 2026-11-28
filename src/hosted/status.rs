use crate::hosted::api::ArtifactMeta;

/// Shared human-readable verification status for hosted artifact listings.
pub(crate) fn verification_status(artifact: &ArtifactMeta) -> &'static str {
    let Some(certificate) = artifact.certificate.as_ref() else {
        return "no cert";
    };
    match certificate
        .verification
        .as_ref()
        .map(|verification| verification.passed)
    {
        Some(true) => "verified",
        Some(false) | None => "unverified",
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
}
