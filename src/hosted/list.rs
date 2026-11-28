use crate::config::Config;
use crate::core::common::format_size;
use crate::hosted::api::ApiClient;
use crate::hosted::status::verification_status;
use anyhow::{Context, Result};

pub fn run(args: crate::cli::ListArgs) -> Result<()> {
    let cfg = Config::load(
        args.api_url,
        args.issuer_url,
        args.client_id,
        args.org,
        args.project,
        args.api_key,
    )?;

    cfg.require_hosted()?;
    let org = cfg.default_org.clone();
    let project = cfg.default_project.clone();

    let mut client = ApiClient::new(cfg)?;
    let artifacts = client
        .list_artifacts()
        .context("failed to list artifacts")?;

    match args.format.as_str() {
        "json" => {
            println!("{}", serde_json::to_string_pretty(&artifacts)?);
        }
        "ids" => {
            for artifact in artifacts {
                println!("{}", artifact.artifact_id);
            }
        }
        _ => {
            println!("Artifacts for org: {}, project: {}", org, project);
            if artifacts.is_empty() {
                println!("No artifacts in project {}.", project);
                return Ok(());
            }
            if args.long {
                println!(
                    "{:<36} {:<8} {:>12} {:<8} {:<10} {:<11} {:<64} NAME",
                    "ARTIFACT ID", "TOKENS", "SIZE", "DTYPE", "CREATED", "VERIFIED", "SHA256"
                );
                for artifact in artifacts {
                    println!(
                        "{:<36} {:<8} {:>12} {:<8} {:<10} {:<11} {:<64} {}",
                        artifact.artifact_id,
                        artifact.num_tokens,
                        format_size(artifact.size_bytes),
                        artifact.dtype,
                        artifact
                            .created_at
                            .split('T')
                            .next()
                            .unwrap_or(&artifact.created_at),
                        verification_status(&artifact),
                        artifact.sha256,
                        artifact.name
                    );
                }
            } else {
                println!(
                    "{:<36} {:<8} {:>12} {:<11} NAME",
                    "ARTIFACT ID", "TOKENS", "SIZE", "VERIFIED"
                );
                for artifact in artifacts {
                    println!(
                        "{:<36} {:<8} {:>12} {:<11} {}",
                        artifact.artifact_id,
                        artifact.num_tokens,
                        format_size(artifact.size_bytes),
                        verification_status(&artifact),
                        artifact.name
                    );
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hosted::api::ArtifactMeta;

    fn artifact_with_certificate(certificate: Option<serde_json::Value>) -> ArtifactMeta {
        let mut value = serde_json::json!({
            "id": "a1",
            "model_name": "cert-model",
            "size_bytes": 100,
            "dtype": "F16",
            "num_tokens": 16,
            "visibility": "private"
        });
        if let Some(certificate) = certificate {
            value["certificate"] = certificate;
        }
        serde_json::from_value(value).unwrap()
    }

    fn certificate_with_verification(passed: bool) -> serde_json::Value {
        serde_json::json!({
            "schema": 1,
            "model_name": "cert-model",
            "kv_layout": {"num_layers": 1, "num_kv_heads": 4, "head_dim": 8},
            "dtype": "F16",
            "quantized": false,
            "verification": {
                "method": "token_exact",
                "passed": passed,
                "tokens": 16,
                "max_abs_logit_delta": 0.0
            }
        })
    }

    #[test]
    fn certificate_in_upload_list_json_includes_certificate_status() {
        let artifact = artifact_with_certificate(Some(certificate_with_verification(true)));
        let value = serde_json::to_value(&artifact).unwrap();
        assert_eq!(value["certificate"]["verification"]["passed"], true);
        assert_eq!(value["certificate"]["model_name"], "cert-model");

        let artifacts = vec![artifact];
        let json = serde_json::to_string_pretty(&artifacts).unwrap();
        assert!(json.contains("\"certificate\""));
        assert!(json.contains("\"passed\": true"));
    }

    #[test]
    fn verification_status_reflects_certificate_evidence() {
        assert_eq!(
            verification_status(&artifact_with_certificate(Some(
                certificate_with_verification(true)
            ))),
            "verified"
        );
        assert_eq!(
            verification_status(&artifact_with_certificate(Some(
                certificate_with_verification(false)
            ))),
            "unverified"
        );

        let mut no_verification = certificate_with_verification(true);
        no_verification
            .as_object_mut()
            .unwrap()
            .remove("verification");
        assert_eq!(
            verification_status(&artifact_with_certificate(Some(no_verification))),
            "unverified"
        );
        assert_eq!(
            verification_status(&artifact_with_certificate(None)),
            "no cert"
        );
    }

    #[test]
    fn hosted_list_does_not_label_forged_verification_as_verified() {
        let mut forged = certificate_with_verification(true);
        forged["schema"] = serde_json::json!(2);
        assert_eq!(
            verification_status(&artifact_with_certificate(Some(forged))),
            "unverified"
        );

        let mut prefix_only = certificate_with_verification(true);
        prefix_only["verification"]["method"] = serde_json::json!("prefix-match");
        assert_eq!(
            verification_status(&artifact_with_certificate(Some(prefix_only))),
            "unverified"
        );
    }
}
