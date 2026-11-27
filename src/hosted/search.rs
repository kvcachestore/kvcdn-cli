use anyhow::{Context, Result};

use crate::cli::SearchArgs;
use crate::config::Config;
use crate::hosted::api::{ApiClient, ArtifactMeta};
use crate::local::tokenize::encode;
use crate::models::engine::{load_model, resolve_revision};

fn verification_status(artifact: &ArtifactMeta) -> &'static str {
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

fn format_table(artifacts: &[ArtifactMeta]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<36} {:<24} {:>8} {:<10} {:<11} MODEL\n",
        "ARTIFACT ID", "MODEL", "TOKENS", "VISIBILITY", "VERIFIED"
    ));
    for artifact in artifacts {
        out.push_str(&format!(
            "{:<36} {:<24} {:>8} {:<10} {:<11}\n",
            artifact.artifact_id,
            artifact.name,
            artifact.num_tokens,
            artifact.visibility,
            verification_status(artifact)
        ));
    }
    out
}

fn format_json(artifacts: &[ArtifactMeta]) -> Result<String> {
    Ok(serde_json::to_string_pretty(artifacts)?)
}

pub fn run(args: SearchArgs) -> Result<()> {
    let cfg = Config::load(None, None, None, None, None, None)?;
    cfg.require_hosted()?;
    if args.model.trim().is_empty() {
        anyhow::bail!("--model is required for hosted search");
    }

    let mut client = ApiClient::new(cfg)?;

    let bundle = load_model(
        &args.model,
        &resolve_revision(args.revision.as_deref()),
        candle_core::DType::F16,
    )?;
    let tokens = encode(&bundle.tokenizer, &args.query, false).context("encoding query")?;
    let hashes = crate::hosted::prefix::prefix_hashes(&tokens);

    let artifacts = client
        .search_artifacts(
            &args.model,
            hashes.prefix_64.as_deref(),
            hashes.prefix_256.as_deref(),
            hashes.prefix_512.as_deref(),
        )
        .context("failed to search hosted artifacts")?;

    match args.format.as_str() {
        "json" => println!("{}", format_json(&artifacts)?),
        _ => {
            if artifacts.is_empty() {
                println!(
                    "no matching hosted KV artifact found for model {}",
                    args.model
                );
                return Ok(());
            }
            print!("{}", format_table(&artifacts));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact(verification: Option<bool>) -> ArtifactMeta {
        let mut value = serde_json::json!({
            "id": "a1",
            "model_name": "Qwen/Qwen3-0.6B",
            "num_tokens": 128,
            "visibility": "private"
        });
        if let Some(passed) = verification {
            value["certificate"] = serde_json::json!({
                "schema": 1,
                "model_name": "Qwen/Qwen3-0.6B",
                "kv_layout": {"num_layers": 1, "num_kv_heads": 4, "head_dim": 8},
                "dtype": "F16",
                "quantized": false,
                "verification": {
                    "method": "token_exact",
                    "passed": passed,
                    "tokens": 128,
                    "max_abs_logit_delta": 0.0
                }
            });
        }
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn search_result_table_shows_id_model_tokens_visibility_and_verification() {
        let table = format_table(&[artifact(Some(true))]);
        assert!(table.contains("ARTIFACT ID"));
        assert!(table.contains("a1"));
        assert!(table.contains("Qwen/Qwen3-0.6B"));
        assert!(table.contains("128"));
        assert!(table.contains("private"));
        assert!(table.contains("verified"));
    }

    #[test]
    fn search_result_table_marks_unverified_and_missing_certificates() {
        let table = format_table(&[artifact(Some(false)), artifact(None)]);
        assert!(table.contains("unverified"));
        assert!(table.contains("no cert"));
    }

    #[test]
    fn search_result_json_contains_artifact_rows() {
        let json = format_json(&[artifact(Some(true))]).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value[0]["artifact_id"], "a1");
        assert_eq!(value[0]["name"], "Qwen/Qwen3-0.6B");
        assert_eq!(value[0]["certificate"]["verification"]["passed"], true);
    }

    #[test]
    fn hosted_search_run_requires_model() {
        let args = SearchArgs {
            hosted: true,
            model: String::new(),
            dir: None,
            query: "hello".to_string(),
            tree: None,
            tree_tokens: 32,
            format: "table".to_string(),
            device: None,
            revision: None,
        };
        let err = run(args).unwrap_err();
        assert!(
            err.to_string().contains("--model"),
            "unexpected error: {err:#}"
        );
    }
}
