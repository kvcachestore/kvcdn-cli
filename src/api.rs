use crate::config::Config;
use crate::crypto::Key;
use crate::token_store::{TokenStore, Tokens};
use anyhow::{anyhow, Context, Result};
use chrono::{Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct UploadMeta {
    pub name: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub dtype: String,
    pub num_tokens: usize,
    pub num_layers: usize,
    pub quantized: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct UploadInitResponse {
    pub artifact_id: String,
    pub upload_url: String,
}

#[allow(dead_code)]
pub struct ApiClient {
    cfg: Config,
    tokens: Tokens,
    key: Key,
    store_dir: PathBuf,
}

#[allow(dead_code)]
impl ApiClient {
    pub fn new(cfg: Config) -> Result<Self> {
        let store_dir = TokenStore::default_dir()?;
        let store = TokenStore::new(&store_dir);
        let key = crate::crypto::load_or_create_key()?;
        let tokens = store
            .load(&key)?
            .ok_or_else(|| anyhow!("not logged in; run `kvcdn login`"))?;
        Ok(Self {
            cfg,
            tokens,
            key,
            store_dir,
        })
    }

    #[cfg(test)]
    pub fn new_with_key_and_store_dir(
        cfg: Config,
        key: Key,
        store_dir: &std::path::Path,
    ) -> Result<Self> {
        let store = TokenStore::new(store_dir);
        let tokens = store
            .load(&key)?
            .ok_or_else(|| anyhow!("not logged in; run `kvcdn login`"))?;
        Ok(Self {
            cfg,
            tokens,
            key,
            store_dir: store_dir.to_path_buf(),
        })
    }

    pub fn init_upload(&mut self, project: &str, meta: &UploadMeta) -> Result<UploadInitResponse> {
        self.ensure_fresh_token()?;
        let url = upload_init_url(&self.cfg.api_url, project)?;
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?;
        let resp = client
            .post(&url)
            .bearer_auth(&self.tokens.access_token)
            .json(meta)
            .send()
            .with_context(|| format!("POST {url}"))?;

        if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
            anyhow::bail!("session expired; run `kvcdn login`");
        }
        if !resp.status().is_success() {
            let text = resp.text().unwrap_or_default();
            anyhow::bail!("upload init failed: {text}");
        }
        resp.json().context("parsing upload init response")
    }

    fn ensure_fresh_token(&mut self) -> Result<()> {
        let needs_refresh = self
            .tokens
            .expires_at
            .map(|t| Utc::now() + ChronoDuration::seconds(60) >= t)
            .unwrap_or(false);
        if !needs_refresh {
            return Ok(());
        }
        let refresh = self
            .tokens
            .refresh_token
            .as_ref()
            .ok_or_else(|| anyhow!("session expired; run `kvcdn login`"))?;

        let oidc = crate::oidc::discover(&self.cfg.issuer_url)?;
        let mut params = std::collections::HashMap::new();
        params.insert("grant_type", "refresh_token");
        params.insert("client_id", self.cfg.client_id.as_str());
        params.insert("refresh_token", refresh.as_str());

        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?;
        let resp = client
            .post(&oidc.token_endpoint)
            .form(&params)
            .send()
            .context("refresh token request")?;
        if !resp.status().is_success() {
            let text = resp.text().unwrap_or_default();
            anyhow::bail!("token refresh failed: {text}");
        }

        #[derive(serde::Deserialize)]
        struct RefreshResponse {
            access_token: String,
            refresh_token: Option<String>,
            expires_in: Option<u64>,
        }
        let r: RefreshResponse = resp.json().context("parsing refresh response")?;
        self.tokens.access_token = r.access_token;
        if let Some(rt) = r.refresh_token {
            self.tokens.refresh_token = Some(rt);
        }
        self.tokens.expires_at = r
            .expires_in
            .map(|s| Utc::now() + ChronoDuration::seconds(s as i64));

        let store = TokenStore::new(&self.store_dir);
        store
            .save(&self.tokens, &self.key)
            .context("failed to save refreshed tokens")?;
        Ok(())
    }
}

#[allow(dead_code)]
fn upload_init_url(api_url: &str, project: &str) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("v1")
        .push("projects")
        .push(project)
        .push("artifacts");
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

        let _init = server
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

        let mut client = ApiClient::new_with_key_and_store_dir(cfg, key, dir.path()).unwrap();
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
    }

    #[test]
    fn init_upload_url_encodes_project() {
        let url = upload_init_url("https://api.example.com", "my/project").unwrap();
        assert!(url.contains("my/project") || url.contains("my%2Fproject"));
        assert!(url.contains("artifacts"));
    }
}
