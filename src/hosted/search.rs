use anyhow::{Context, Result};

use crate::cli::SearchArgs;
use crate::config::Config;
use crate::hosted::api::{ApiClient, ArtifactMeta};
use crate::hosted::prefix::prefix_hashes;
use crate::hosted::status::verification_status;
use crate::local::tokenize::encode_for_cache;
use crate::models::engine::{load_tokenizer, resolve_revision};

/// A prefix hash only means something when the query has at least 64 tokens.
const MIN_PREFIX_QUERY_TOKENS: usize = 64;

fn format_table(artifacts: &[ArtifactMeta]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<36} {:<24} {:>8} {:<10} {:<11}\n",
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

/// Flags accepted by local search that have no effect in hosted mode.
/// `tree_tokens` has a CLI default, so only an explicitly supplied flag warns.
fn ignored_hosted_flags(args: &SearchArgs, raw_args: &[String]) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    if args.tree.is_some() {
        ignored.push("--tree");
    }
    if raw_args
        .iter()
        .any(|arg| arg == "--tree-tokens" || arg.starts_with("--tree-tokens="))
    {
        ignored.push("--tree-tokens");
    }
    if args.device.is_some() {
        ignored.push("--device");
    }
    ignored
}

pub fn run(args: SearchArgs) -> Result<()> {
    let cfg = Config::load(None, None, None, None, None, None)?;
    cfg.require_hosted()?;
    if args.model.trim().is_empty() {
        anyhow::bail!("--model is required for hosted search");
    }

    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    for flag in ignored_hosted_flags(&args, &raw_args) {
        eprintln!("warning: {flag} is ignored in hosted mode");
    }

    let mut client = ApiClient::new(cfg)?;
    run_with_client(args, &mut client)
}

pub(crate) fn run_with_client(args: SearchArgs, client: &mut ApiClient) -> Result<()> {
    // Authenticate before any tokenizer/network work so unauthenticated users
    // get a clear error immediately.
    client
        .require_credentials()
        .context("hosted search authentication")?;

    let tokenizer = load_tokenizer(&args.model, &resolve_revision(args.revision.as_deref()))
        .with_context(|| format!("loading tokenizer for model {}", args.model))?;
    run_with_client_and_tokenizer(args, client, &tokenizer)
}

/// Shared implementation with an injectable tokenizer and API client so hash
/// agreement can be tested without downloading model files.
pub(crate) fn run_with_client_and_tokenizer(
    args: SearchArgs,
    client: &mut ApiClient,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<()> {
    client
        .require_credentials()
        .context("hosted search authentication")?;

    let tokens = encode_for_cache(tokenizer, &args.query).context("encoding query")?;
    if tokens.len() < MIN_PREFIX_QUERY_TOKENS {
        anyhow::bail!(
            "hosted prefix search requires at least 64 query tokens (got {})",
            tokens.len()
        );
    }
    let hashes = prefix_hashes(&tokens);
    if hashes.prefix_64.is_none() && hashes.prefix_256.is_none() && hashes.prefix_512.is_none() {
        anyhow::bail!("hosted prefix search requires at least 64 query tokens");
    }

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
    use crate::hosted::credential_store::{FailingCredentialStore, StaticCredentialStore};
    use crate::hosted::prefix::prefix_hashes;
    use crate::local::tokenize::{bos_tokenizer, encode, encode_for_cache};

    fn artifact_with_certificate(certificate: Option<serde_json::Value>) -> ArtifactMeta {
        let mut value = serde_json::json!({
            "id": "a1",
            "model_name": "Qwen/Qwen3-0.6B",
            "num_tokens": 128,
            "visibility": "private"
        });
        if let Some(certificate) = certificate {
            value["certificate"] = certificate;
        }
        serde_json::from_value(value).unwrap()
    }

    fn artifact(verification: Option<bool>) -> ArtifactMeta {
        let certificate = verification.map(|passed| {
            serde_json::json!({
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
            })
        });
        artifact_with_certificate(certificate)
    }

    fn search_args(query: &str) -> SearchArgs {
        SearchArgs {
            hosted: true,
            model: "m".to_string(),
            dir: None,
            query: query.to_string(),
            tree: None,
            tree_tokens: 32,
            format: "table".to_string(),
            device: None,
            revision: None,
        }
    }

    fn test_client(server: &mockito::Server) -> ApiClient {
        let base = server.url();
        let cfg = Config::load(
            Some(base.clone()),
            Some(base),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();
        ApiClient::with_credential_store(
            cfg,
            Box::new(StaticCredentialStore::api_key(
                "kv_test_key_123".to_string(),
            )),
        )
        .unwrap()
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

    fn columns(line: &str) -> Vec<String> {
        let mut parts = line.split_whitespace();
        let mut first = parts.next().unwrap_or("").to_string();
        // The header's first label is the two-word "ARTIFACT ID".
        if first == "ARTIFACT" {
            first = format!("{first} {}", parts.next().unwrap());
        }
        let mut cols = vec![first];
        cols.extend(parts.map(str::to_string));
        cols
    }

    #[test]
    fn search_result_table_header_and_rows_have_matching_column_count() {
        let table = format_table(&[artifact(Some(true))]);
        let mut lines = table.lines();
        let header = lines.next().unwrap();
        let row = lines.next().unwrap();
        assert_eq!(
            columns(header).len(),
            columns(row).len(),
            "header: {header}\nrow: {row}"
        );
        assert_eq!(columns(header).len(), 5);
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
    fn search_result_marks_certificate_without_verification_unverified() {
        let certificate = serde_json::json!({
            "schema": 1,
            "model_name": "Qwen/Qwen3-0.6B",
            "kv_layout": {"num_layers": 1, "num_kv_heads": 4, "head_dim": 8},
            "dtype": "F16",
            "quantized": false
        });
        let table = format_table(&[artifact_with_certificate(Some(certificate))]);
        assert!(table.contains("unverified"));
        assert!(!table.contains("no cert"));
    }

    #[test]
    fn hosted_search_run_requires_model() {
        let mut args = search_args("");
        args.model = String::new();
        let err = run(args).unwrap_err();
        assert!(
            err.to_string().contains("--model"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn hosted_search_rejects_query_shorter_than_64_tokens() {
        let server = mockito::Server::new();
        let mut client = test_client(&server);
        let tokenizer = bos_tokenizer();
        let err = run_with_client_and_tokenizer(search_args("hello"), &mut client, &tokenizer)
            .unwrap_err();
        assert!(
            err.to_string().contains("at least 64 query tokens"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn hosted_search_uses_cache_tokenization_for_prefix_query_params() {
        let mut server = mockito::Server::new();
        let base = server.url();
        let tokenizer = bos_tokenizer();
        let query = "a ".repeat(600);
        let hashes = prefix_hashes(&encode_for_cache(&tokenizer, &query).unwrap());
        let expected_query = format!(
            "model=m&prefix_64={}&prefix_256={}&prefix_512={}",
            hashes.prefix_64.as_deref().unwrap(),
            hashes.prefix_256.as_deref().unwrap(),
            hashes.prefix_512.as_deref().unwrap()
        );
        let search = server
            .mock("GET", "/api/v1/artifacts/search")
            .match_query(mockito::Matcher::Exact(expected_query))
            .match_header("authorization", "Bearer kv_test_key_123")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"artifacts":[]}"#)
            .create();

        let mut client = test_client(&server);
        run_with_client_and_tokenizer(search_args(&query), &mut client, &tokenizer).unwrap();
        assert!(
            search.matched(),
            "search request did not carry the cached prefix hashes (base {base})"
        );
    }

    #[test]
    fn hosted_search_cached_and_query_prefix_hashes_agree() {
        let tokenizer = bos_tokenizer();
        let text = "a ".repeat(600);
        let cached = prefix_hashes(&encode_for_cache(&tokenizer, &text).unwrap());
        let query = prefix_hashes(&encode_for_cache(&tokenizer, &text).unwrap());
        assert_eq!(cached, query);
        assert!(cached.prefix_64.is_some());
    }

    #[test]
    fn hosted_search_prefix_hashes_differ_without_special_tokens() {
        let tokenizer = bos_tokenizer();
        let query = "a ".repeat(600);
        let cached = prefix_hashes(&encode_for_cache(&tokenizer, &query).unwrap());
        let uncached = prefix_hashes(&encode(&tokenizer, &query, false).unwrap());
        assert_ne!(cached, uncached);
    }

    #[test]
    fn hosted_search_checks_credentials_before_tokenization() {
        let server = mockito::Server::new();
        let base = server.url();
        let cfg = Config::load(
            Some(base.clone()),
            Some(base),
            Some("test-client".to_string()),
            None,
            None,
            None,
        )
        .unwrap();
        let mut client =
            ApiClient::with_credential_store(cfg, Box::new(FailingCredentialStore)).unwrap();
        let err =
            run_with_client_and_tokenizer(search_args("hello"), &mut client, &bos_tokenizer())
                .unwrap_err();
        assert!(
            format!("{err:#}").contains("not logged in"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn ignored_hosted_flags_are_reported() {
        let mut args = search_args("hello");
        args.tree = Some(2);
        args.device = Some(candle_core::Device::Cpu);
        let raw = vec![
            "--tree".to_string(),
            "--tree-tokens=16".to_string(),
            "--device".to_string(),
            "cpu".to_string(),
        ];
        assert_eq!(
            ignored_hosted_flags(&args, &raw),
            vec!["--tree", "--tree-tokens", "--device"]
        );
        assert_eq!(
            ignored_hosted_flags(&args, &[]),
            vec!["--tree", "--device"],
            "tree_tokens must only warn when explicitly supplied"
        );

        let plain = search_args("hello");
        assert!(ignored_hosted_flags(&plain, &[]).is_empty());
    }

    #[test]
    fn search_result_table_does_not_label_prefix_only_evidence_as_verified() {
        let mut certificate = serde_json::json!({
            "schema": 1,
            "model_name": "Qwen/Qwen3-0.6B",
            "kv_layout": {"num_layers": 1, "num_kv_heads": 4, "head_dim": 8},
            "dtype": "F16",
            "quantized": false
        });
        certificate["verification"] = serde_json::json!({
            "method": "prefix-match", "passed": true,
            "tokens": 128, "max_abs_logit_delta": 0.0
        });
        let table = format_table(&[artifact_with_certificate(Some(certificate))]);
        let row = table.lines().nth(1).expect("table row");
        assert_eq!(columns(row)[4], "unverified", "table was {table}");
    }
}
