use crate::config::Config;
use crate::crypto::Key;
use crate::token_store::{TokenStore, Tokens};
use anyhow::{Context, Result, anyhow};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct UploadMeta {
    pub model_name: String,
    pub dtype: String,
    pub num_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visibility: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct UploadInitResponse {
    pub artifact_id: String,
    pub url: String,
    pub method: String,
    pub expires_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ConfirmUploadResponse {
    pub id: String,
    pub model_name: String,
    pub dtype: String,
    pub num_tokens: u64,
    pub visibility: String,
    pub size_bytes: u64,
    pub checksum: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
enum Auth {
    ApiKey(String),
    Oidc(Tokens),
}

#[allow(dead_code)]
pub struct ApiClient {
    cfg: Config,
    auth: Auth,
    key: Key,
    store_dir: PathBuf,
}

#[allow(dead_code)]
impl ApiClient {
    pub fn new(cfg: Config) -> Result<Self> {
        let store_dir = TokenStore::default_dir()?;
        let key = crate::crypto::load_or_create_key()?;

        let auth = if let Some(api_key) = cfg.api_key.clone() {
            Auth::ApiKey(api_key)
        } else {
            let store = TokenStore::new(&store_dir);
            let tokens = store
                .load(&key)?
                .ok_or_else(|| anyhow!("not logged in; run `kvcdn login`"))?;
            Auth::Oidc(tokens)
        };

        Ok(Self {
            cfg,
            auth,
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
        let tokens = TokenStore::new(store_dir)
            .load(&key)?
            .ok_or_else(|| anyhow!("not logged in; run `kvcdn login`"))?;
        Ok(Self {
            cfg,
            auth: Auth::Oidc(tokens),
            key,
            store_dir: store_dir.to_path_buf(),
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

    pub fn init_upload(&mut self, meta: &UploadMeta) -> Result<UploadInitResponse> {
        let token = self.bearer_token()?;
        let url = upload_init_url(&self.cfg.api_url)?;
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?;
        let resp = client
            .post(&url)
            .bearer_auth(&token)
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

    pub fn confirm_upload(
        &mut self,
        artifact_id: &str,
        size_bytes: Option<u64>,
        checksum: Option<&str>,
    ) -> Result<ConfirmUploadResponse> {
        let token = self.bearer_token()?;
        let url = confirm_upload_url(&self.cfg.api_url, artifact_id)?;
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?;

        #[derive(Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            size_bytes: Option<u64>,
            #[serde(
                skip_serializing_if = "Option::is_none",
                serialize_with = "serialize_checksum"
            )]
            checksum: Option<&'a str>,
        }

        fn serialize_checksum<S>(checksum: &Option<&str>, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            match checksum {
                Some(s) => serializer.serialize_str(s),
                None => serializer.serialize_none(),
            }
        }

        let body = Body {
            size_bytes,
            checksum,
        };

        let resp = client
            .post(&url)
            .bearer_auth(&token)
            .json(&body)
            .send()
            .with_context(|| format!("POST {url}"))?;

        if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
            anyhow::bail!("session expired; run `kvcdn login`");
        }
        if !resp.status().is_success() {
            let text = resp.text().unwrap_or_default();
            anyhow::bail!("confirm upload failed: {text}");
        }
        resp.json().context("parsing confirm upload response")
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

fn upload_init_url(api_url: &str) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("api")
        .push("v1")
        .push("artifacts")
        .push("upload-url");
    Ok(url.to_string())
}

fn confirm_upload_url(api_url: &str, artifact_id: &str) -> Result<String> {
    let mut url = url::Url::parse(api_url)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("cannot modify URL path"))?
        .push("api")
        .push("v1")
        .push("artifacts")
        .push(artifact_id)
        .push("confirm-upload");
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

        let body = r#"{"artifact_id":"abc","url":"https://example.com/upload","method":"PUT","expires_at":"2025-01-01T00:00:00Z"}"#;
        let _init = server
            .mock("POST", "/api/v1/artifacts/upload-url")
            .match_header("authorization", "Bearer new_token")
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
        )
        .unwrap();

        let mut client = ApiClient::new_with_key_and_store_dir(cfg, key, dir.path()).unwrap();
        let meta = UploadMeta {
            model_name: "test".to_string(),
            dtype: "F16".to_string(),
            num_tokens: 32,
            visibility: None,
            size_bytes: Some(100),
            checksum: Some("abc".to_string()),
        };
        let resp = client.init_upload(&meta).unwrap();

        assert_eq!(resp.artifact_id, "abc");
        assert_eq!(resp.url, "https://example.com/upload");
        assert_eq!(resp.method, "PUT");
    }

    #[test]
    fn api_client_uses_api_key_and_skips_oidc_refresh() {
        let mut server = mockito::Server::new();
        let base = server.url();

        let body = r#"{"artifact_id":"artifact-1","url":"https://example.com/upload","method":"PUT","expires_at":"2025-01-01T00:00:00Z"}"#;
        let _init = server
            .mock("POST", "/api/v1/artifacts/upload-url")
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
            Some("kv_test_key_123".to_string()),
        )
        .unwrap();

        let mut client = ApiClient::new_with_api_key(cfg, "kv_test_key_123".to_string()).unwrap();
        let meta = UploadMeta {
            model_name: "api-key-model".to_string(),
            dtype: "F16".to_string(),
            num_tokens: 64,
            visibility: Some("public".to_string()),
            size_bytes: Some(200),
            checksum: Some("deadbeef".to_string()),
        };
        let resp = client.init_upload(&meta).unwrap();
        assert_eq!(resp.artifact_id, "artifact-1");
        assert_eq!(resp.method, "PUT");
    }

    #[test]
    fn init_upload_url_uses_api_v1_artifacts_upload_url() {
        let url = upload_init_url("https://api.example.com").unwrap();
        assert!(url.contains("/api/v1/artifacts/upload-url"));
    }

    #[test]
    fn confirm_upload_url_includes_artifact_id() {
        let url = confirm_upload_url("https://api.example.com", "abc").unwrap();
        assert!(url.contains("/api/v1/artifacts/abc/confirm-upload"));
    }
}
