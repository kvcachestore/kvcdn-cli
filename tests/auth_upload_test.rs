use kvcdn::api::{ApiClient, UploadMeta};
use kvcdn::config::Config;
use kvcdn::crypto;
use kvcdn::token_store::{TokenStore, Tokens};
use chrono::{Duration as ChronoDuration, Utc};

#[test]
fn api_client_refreshes_expired_token_and_initiates_upload() {
    let dir = tempfile::tempdir().unwrap();
    let key = crypto::load_or_create_key().unwrap();
    let store = TokenStore::new(dir.path());
    let tokens = Tokens {
        access_token: "old_token".to_string(),
        refresh_token: Some("refresh_token_123".to_string()),
        expires_at: Some(Utc::now() - ChronoDuration::seconds(10)),
    };
    store.save(&tokens, &key).unwrap();

    let mut server = mockito::Server::new();
    let base = server.url();

    // Mock OIDC discovery.
    let discovery = server
        .mock("GET", "/.well-known/openid-configuration")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(format!(
            r#"{{"authorization_endpoint":"{base}/auth","token_endpoint":"{base}/token"}}"#
        ))
        .create();

    // Mock token refresh.
    let refresh = server
        .mock("POST", "/token")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(r#"{"access_token":"new_token","expires_in":3600}"#)
        .create();

    // Mock upload init.
    let init = server
        .mock("POST", "/v1/projects/default/artifacts")
        .match_header("authorization", "Bearer new_token")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(r#"{"artifact_id":"abc","upload_url":"https://example.com/upload"}"#)
        .create();

    let cfg = Config::load(
        Some(base.clone()),
        Some(base.clone()),
        Some("test-client".to_string()),
        None,
    )
    .unwrap();

    let mut client = ApiClient::new_with_store_dir(cfg, dir.path()).unwrap();
    let meta = UploadMeta {
        name: "test".to_string(),
        size_bytes: 100,
        sha256: "abc".to_string(),
        dtype: "F16".to_string(),
        num_tokens: 32,
        num_layers: 28,
        quantized: false,
    };
    let resp = client.init_upload("default", &meta).unwrap();

    assert_eq!(resp.artifact_id, "abc");
    assert_eq!(resp.upload_url, "https://example.com/upload");

    discovery.assert();
    refresh.assert();
    init.assert();
}
