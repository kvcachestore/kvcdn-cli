use crate::config::Config;
use crate::crypto::Key;
use crate::token_store::{TokenStore, Tokens};
use anyhow::{Context, Result, anyhow};
use chrono::{Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadMeta {
    pub name: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub dtype: String,
    pub storage_dtype: Option<String>,
    pub num_tokens: usize,
    pub num_layers: usize,
    pub quantized: bool,
    pub visibility: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactMeta {
    pub artifact_id: String,
    pub name: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub dtype: String,
    pub storage_dtype: Option<String>,
    pub num_tokens: usize,
    pub num_layers: usize,
    pub quantized: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ListArtifactsResponse {
    pub artifacts: Vec<ArtifactMeta>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownloadInitResponse {
    pub artifact_id: String,
    pub download_url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UploadInitResponse {
    pub artifact_id: String,
    pub upload_url: String,
}

#[derive(Debug, Clone)]
enum Auth {
    ApiKey(String),
    Oidc(Tokens),
}

pub struct ApiClient {
    cfg: Config,
    auth: Auth,
    key: Key,
    store_dir: PathBuf,
    client: crate::http::Client,
}

impl ApiClient {
    pub fn new(cfg: Config) -> Result<Self> {
        let store_dir = TokenStore::default_dir()?;
        let key = crate::crypto::load_or_create_key()?;

        let api_key = if let Some(api_key) = cfg.api_key.clone() {
            Some(api_key)
        } else {
            crate::api_key::load_stored_api_key().ok().flatten()
        };

        let auth = if let Some(api_key) = api_key {
            Auth::ApiKey(api_key)
        } else {
            let store = TokenStore::new(&store_dir);
            let tokens = store.load(&key)?.ok_or_else(|| {
                anyhow!("not logged in; run `kvcdn login` or `kvcdn api-key set <key>`")
            })?;
            Auth::Oidc(tokens)
        };

        Ok(Self {
            cfg,
            auth,
            key,
            store_dir,
            client: crate::http::Client::default_timeout()?,
        })
    }

    #[cfg(test)]
    pub fn new_with_key_and_store_dir(
        cfg: Config,
        key: Key,
        store_dir: &std::path::Path,
    ) -> Result<Self> {
        let tokens = TokenStore::new(store_dir)
            .load(&key)?
            .ok_or_else(|| anyhow!("not logged in; run `kvcdn login`"))?;
        Ok(Self {
            cfg,
            auth: Auth::Oidc(tokens),
            key,
            store_dir: store_dir.to_path_buf(),
            client: crate::http::Client::default_timeout()?,
        })
    }

    #[cfg(test)]
    pub fn new_with_api_key(cfg: Config, api_key: String) -> Result<Self> {
        let key = crate::crypto::load_or_create_key()?;
        let store_dir = TokenStore::default_dir()?;
        Ok(Self {
            cfg,
            auth: Auth::ApiKey(api_key),
            key,
            store_dir,
            client: crate::http::Client::default_timeout()?,
        })
    }

    fn bearer_token(&mut self) -> Result<String> {
        match &self.auth {
            Auth::ApiKey(k) => Ok(k.clone()),
            Auth::Oidc(_) => {
                self.ensure_fresh_token()?;
                match &self.auth {
                    Auth::Oidc(tokens) => Ok(tokens.access_token.clone()),
                    _ => unreachable!(),
                }
            }
        }
    }

    pub fn init_upload(
        &mut self,
        org: &str,
        project: &str,
        meta: &UploadMeta,
    ) -> Result<UploadInitResponse> {
        let token = self.bearer_token()?;
        let url = upload_init_url(&self.cfg.api_url, org, project)?;
        let resp = self
            .client
            .post_json(&url, &token, meta)
            .with_context(|| format!("POST {url}"))?;
        let resp = crate::http::Client::require_auth_success(resp, &url)?;
        resp.json().context("parsing upload init response")
    }

    pub fn complete_upload(&mut self, org: &str, project: &str, artifact_id: &str) -> Result<()> {
        let token = self.bearer_token()?;
        let url = complete_upload_url(&self.cfg.api_url, org, project, artifact_id)?;
        let resp = self
            .client
            .post_empty_bearer(&url, &token)
            .with_context(|| format!("POST {url}"))?;
        crate::http::Client::require_auth_success(resp, &url)?;
        Ok(())
    }

    pub fn delete_artifact(&mut self, artifact_id: &str, org: &str, project: &str) -> Result<()> {
        let token = self.bearer_token()?;
        let url = delete_artifact_url(&self.cfg.api_url, org, project, artifact_id)?;
        let resp = self
            .client
            .delete_bearer(&url, &token)
            .with_context(|| format!("DELETE {url}"))?;
        crate::http::Client::require_auth_success(resp, &url)?;
        Ok(())
    }

    pub fn list_artifacts(&mut self, org: &str, project: &str) -> Result<Vec<ArtifactMeta>> {
        let token = self.bearer_token()?;
        let url = list_artifacts_url(&self.cfg.api_url, org, project)?;
        let resp = self
            .client
            .get_bearer(&url, &token)
            .with_context(|| format!("GET {url}"))?;
        let resp = crate::http::Client::require_auth_success(resp, &url)?;
        let body: ListArtifactsResponse = resp.json().context("parsing artifact list response")?;
        Ok(body.artifacts)
    }

    pub fn get_download_url(
        &mut self,
        artifact_id: &str,
        org: &str,
        project: &str,
    ) -> Result<DownloadInitResponse> {
        let token = self.bearer_token()?;
        let url = download_artifact_url(&self.cfg.api_url, org, project, artifact_id)?;
        let resp = self
            .client
            .get_bearer(&url, &token)
            .with_context(|| format!("GET {url}"))?;
        let resp = crate::http::Client::require_auth_success(resp, &url)?;
        let body: DownloadInitResponse = resp.json().context("parsing download init response")?;
        Ok(body)
    }

    /// Verify the current API key and return the customer_id returned by the backend.
    pub fn whoami_customer_id(&mut self) -> Result<String> {
        use crate::http::Client;
        let token = self.bearer_token()?;
        let mut url = url::Url::parse(&self.cfg.api_url)?;
        url.path_segments_mut()
            .map_err(|_| anyhow!("cannot modify URL path"))?
            .push("v1")
            .push("api-keys")
            .push("verify");
        let url = url.to_string();
        let resp = self
            .client
            .post_empty_bearer(&url, &token)
            .with_context(|| format!("POST {url}"))?;
        let resp = Client::require_success(resp, &url)?;
        #[derive(Deserialize)]
        struct VerifyResponse {
            customer_id: String,
        }
        let body: VerifyResponse = resp.json().context("parsing verify response")?;
        Ok(body.customer_id)
    }

    fn ensure_fresh_token(&mut self) -> Result<()> {
        let tokens = match &mut self.auth {
            Auth::Oidc(tokens) => tokens,
            Auth::ApiKey(_) => return Ok(()),
        };

        let needs_refresh = tokens
            .expires_at
            .map(|t| Utc::now() + ChronoDuration::seconds(60) >= t)
            .unwrap_or(false);
        if !needs_refresh {
            return Ok(());
        }
        let refresh = tokens
            .refresh_token
            .as_ref()
            .ok_or_else(|| anyhow!("session expired; run `kvcdn login`"))?;

        let oidc = crate::oidc::discover(&self.cfg.issuer_url)?;
        let mut params = std::collections::HashMap::new();
        params.insert("grant_type", "refresh_token");
        params.insert("client_id", self.cfg.client_id.as_str());
        params.insert("refresh_token", refresh.as_str());

        let resp = self
            .client
            .post_form(&oidc.token_endpoint, &params)
            .context("refresh token request")?;
        let resp = crate::http::Client::require_success(resp, &oidc.token_endpoint)?;

        #[derive(serde::Deserialize)]
        struct RefreshResponse {
            access_token: String,
            refresh_token: Option<String>,
            expires_in: Option<u64>,
        }
        let r: RefreshResponse = resp.json().context("parsing refresh response")?;
        tokens.access_token = r.access_token;
        if let Some(rt) = r.refresh_token {
            tokens.refresh_token = Some(rt);
        }
        tokens.expires_at = r
            .expires_in
            .map(|s| Utc::now() + ChronoDuration::seconds(s as i64));

        let store = TokenStore::new(&self.store_dir);
        store
            .save(tokens, &self.key)
            .context("failed to save refreshed tokens")?;
        Ok(())
    }
}

fn upload_init_url(api_url: &str, org: &str, project: &str) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("v1")
        .push("orgs")
        .push(org)
        .push("projects")
        .push(project)
        .push("artifacts");
    Ok(url.to_string())
}

fn delete_artifact_url(
    api_url: &str,
    org: &str,
    project: &str,
    artifact_id: &str,
) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("v1")
        .push("orgs")
        .push(org)
        .push("projects")
        .push(project)
        .push("artifacts")
        .push(artifact_id);
    Ok(url.to_string())
}

fn list_artifacts_url(api_url: &str, org: &str, project: &str) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("v1")
        .push("orgs")
        .push(org)
        .push("projects")
        .push(project)
        .push("artifacts");
    Ok(url.to_string())
}

fn download_artifact_url(
    api_url: &str,
    org: &str,
    project: &str,
    artifact_id: &str,
) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("v1")
        .push("orgs")
        .push(org)
        .push("projects")
        .push(project)
        .push("artifacts")
        .push(artifact_id)
        .push("download");
    Ok(url.to_string())
}

fn complete_upload_url(
    api_url: &str,
    org: &str,
    project: &str,
    artifact_id: &str,
) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("v1")
        .push("orgs")
        .push(org)
        .push("projects")
        .push(project)
        .push("artifacts")
        .push(artifact_id)
        .push("complete");
    Ok(url.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::crypto::random_key;
    use crate::token_store::{TokenStore, Tokens};
    use chrono::{Duration as ChronoDuration, Utc};

    #[test]
    fn api_client_refreshes_expired_token_and_initiates_upload() {
        let dir = tempfile::tempdir().unwrap();
        let key = random_key();
        let store = TokenStore::new(dir.path());
        let tokens = Tokens {
            access_token: "old_token".to_string(),
            refresh_token: Some("refresh_token_123".to_string()),
            expires_at: Some(Utc::now() - ChronoDuration::seconds(10)),
        };
        store.save(&tokens, &key).unwrap();

        let mut server = mockito::Server::new();
        let base = server.url();

        let _discovery = server
            .mock("GET", "/.well-known/openid-configuration")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(format!(
                r#"{{"authorization_endpoint":"{base}/auth","token_endpoint":"{base}/token"}}"#
            ))
            .create();

        let _refresh = server
            .mock("POST", "/token")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"access_token":"new_token","expires_in":3600}"#)
            .create();

        let body = r#"{"artifact_id":"abc","upload_url":"https://example.com/upload"}"#;
        let _init = server
            .mock("POST", "/v1/orgs/default/projects/default/artifacts")
            .match_header("authorization", "Bearer new_token")
            .with_status(201)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            None,
        )
        .unwrap();

        let mut client = ApiClient::new_with_key_and_store_dir(cfg, key, dir.path()).unwrap();
        let meta = UploadMeta {
            name: "test".to_string(),
            size_bytes: 100,
            sha256: "deadbeef".repeat(8),
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            num_tokens: 32,
            num_layers: 28,
            quantized: false,
            visibility: "private".to_string(),
        };
        let resp = client.init_upload("default", "default", &meta).unwrap();

        assert_eq!(resp.artifact_id, "abc");
        assert_eq!(resp.upload_url, "https://example.com/upload");
    }

    #[test]
    fn api_client_uses_api_key_and_skips_oidc_refresh() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let body = r#"{"artifact_id":"artifact-1","upload_url":"https://example.com/upload"}"#;
        let _init = server
            .mock("POST", "/v1/orgs/default/projects/default/artifacts")
            .match_header("authorization", "Bearer kv_test_key_123")
            .with_status(201)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_test_key_123".to_string()).unwrap();
        let meta = UploadMeta {
            name: "api-key-model".to_string(),
            size_bytes: 200,
            sha256: "deadbeef".repeat(8),
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            num_tokens: 64,
            num_layers: 28,
            quantized: false,
            visibility: "private".to_string(),
        };
        let resp = client.init_upload("default", "default", &meta).unwrap();
        assert_eq!(resp.artifact_id, "artifact-1");
        assert_eq!(resp.upload_url, "https://example.com/upload");
    }

    #[test]
    fn init_upload_url_uses_v1_orgs_projects_artifacts() {
        let url = upload_init_url("https://api.example.com", "default", "default").unwrap();
        assert!(url.contains("/v1/orgs/default/projects/default/artifacts"));
    }

    #[test]
    fn delete_artifact_url_uses_v1_orgs_projects_artifacts_id() {
        let url = delete_artifact_url("https://api.example.com", "default", "acme", "abc").unwrap();
        assert!(url.contains("/v1/orgs/default/projects/acme/artifacts/abc"));
    }

    #[test]
    fn list_artifacts_url_uses_v1_orgs_projects_artifacts() {
        let url = list_artifacts_url("https://api.example.com", "default", "acme").unwrap();
        assert!(url.contains("/v1/orgs/default/projects/acme/artifacts"));
    }

    #[test]
    fn download_artifact_url_uses_v1_orgs_projects_artifacts_id_download() {
        let url =
            download_artifact_url("https://api.example.com", "default", "acme", "abc").unwrap();
        assert!(url.contains("/v1/orgs/default/projects/acme/artifacts/abc/download"));
    }

    #[test]
    fn api_client_uses_api_key_to_delete_artifact() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let _delete = server
            .mock(
                "DELETE",
                "/v1/orgs/default/projects/acme/artifacts/artifact-1",
            )
            .match_header("authorization", "Bearer kv_test_key_123")
            .with_status(204)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_test_key_123".to_string()).unwrap();
        client
            .delete_artifact("artifact-1", "default", "acme")
            .unwrap();
    }

    #[test]
    fn api_client_completes_upload() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let _complete = server
            .mock(
                "POST",
                "/v1/orgs/acme/projects/widgets/artifacts/artifact-2/complete",
            )
            .match_header("authorization", "Bearer kv_test_key_123")
            .with_status(200)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_test_key_123".to_string()).unwrap();
        client
            .complete_upload("acme", "widgets", "artifact-2")
            .unwrap();
    }

    #[test]
    fn api_client_lists_artifacts() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let body = r#"{"artifacts":[{"artifact_id":"a1","name":"first","size_bytes":100,"sha256":"deadbeef","dtype":"F16","storage_dtype":null,"num_tokens":8,"num_layers":2,"quantized":false,"created_at":"2024-01-01T00:00:00Z"}]}"#;
        let _list = server
            .mock("GET", "/v1/orgs/acme/projects/widgets/artifacts")
            .match_header("authorization", "Bearer kv_test_key_123")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_test_key_123".to_string()).unwrap();
        let artifacts = client.list_artifacts("acme", "widgets").unwrap();
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].artifact_id, "a1");
        assert_eq!(artifacts[0].name, "first");
    }

    #[test]
    fn api_client_gets_download_url() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let body = r#"{"artifact_id":"a1","download_url":"https://example.com/download"}"#;
        let _download = server
            .mock(
                "GET",
                "/v1/orgs/acme/projects/widgets/artifacts/a1/download",
            )
            .match_header("authorization", "Bearer kv_test_key_123")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_test_key_123".to_string()).unwrap();
        let resp = client.get_download_url("a1", "acme", "widgets").unwrap();
        assert_eq!(resp.artifact_id, "a1");
        assert_eq!(resp.download_url, "https://example.com/download");
    }

    #[test]
    fn api_client_full_remote_round_trip_with_api_key() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let _init = server
            .mock("POST", "/v1/orgs/acme/projects/widgets/artifacts")
            .match_header("authorization", "Bearer kv_round_trip_key")
            .with_status(201)
            .with_header("content-type", "application/json")
            .with_body(r#"{"artifact_id":"rt1","upload_url":"https://example.com/upload"}"#)
            .create();

        let _complete = server
            .mock(
                "POST",
                "/v1/orgs/acme/projects/widgets/artifacts/rt1/complete",
            )
            .match_header("authorization", "Bearer kv_round_trip_key")
            .with_status(200)
            .create();

        let _list = server
            .mock("GET", "/v1/orgs/acme/projects/widgets/artifacts")
            .match_header("authorization", "Bearer kv_round_trip_key")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"artifacts":[{"artifact_id":"rt1","name":"rt","size_bytes":1,"sha256":"aa","dtype":"F16","storage_dtype":null,"num_tokens":1,"num_layers":1,"quantized":false,"created_at":"2024-01-01T00:00:00Z"}]}"#)
            .create();

        let _download = server
            .mock(
                "GET",
                "/v1/orgs/acme/projects/widgets/artifacts/rt1/download",
            )
            .match_header("authorization", "Bearer kv_round_trip_key")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"artifact_id":"rt1","download_url":"https://example.com/dl"}"#)
            .create();

        let _delete = server
            .mock("DELETE", "/v1/orgs/acme/projects/widgets/artifacts/rt1")
            .match_header("authorization", "Bearer kv_round_trip_key")
            .with_status(204)
            .create();

        let cfg = Config::load(
            Some(base.clone()),
            Some(base.clone()),
            Some("test-client".to_string()),
            None,
            None,
            Some("kv_round_trip_key".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_round_trip_key".to_string()).unwrap();

        let meta = UploadMeta {
            name: "rt".to_string(),
            size_bytes: 1,
            sha256: "aa".to_string(),
            dtype: "F16".to_string(),
            storage_dtype: None,
            num_tokens: 1,
            num_layers: 1,
            quantized: false,
            visibility: "private".to_string(),
        };
        let init = client.init_upload("acme", "widgets", &meta).unwrap();
        assert_eq!(init.artifact_id, "rt1");

        client
            .complete_upload("acme", "widgets", &init.artifact_id)
            .unwrap();

        let artifacts = client.list_artifacts("acme", "widgets").unwrap();
        assert!(artifacts.iter().any(|a| a.artifact_id == "rt1"));

        let download = client.get_download_url("rt1", "acme", "widgets").unwrap();
        assert_eq!(download.download_url, "https://example.com/dl");

        client.delete_artifact("rt1", "acme", "widgets").unwrap();
    }
}
