#![allow(dead_code)]

use crate::token_store::Tokens;
use anyhow::{Context, Result};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use chrono::{Duration as ChronoDuration, Utc};
use rand::RngCore;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use url::Url;

#[derive(Debug, Clone, Deserialize)]
pub struct OidcConfig {
    pub authorization_endpoint: String,
    pub token_endpoint: String,
}

pub fn discover(issuer_url: &str) -> Result<OidcConfig> {
    let url = format!(
        "{}/.well-known/openid-configuration",
        issuer_url.trim_end_matches('/')
    );
    let resp = reqwest::blocking::get(&url)
        .with_context(|| format!("fetching OIDC discovery from {url}"))?;
    if !resp.status().is_success() {
        anyhow::bail!("OIDC discovery returned {}", resp.status());
    }
    resp.json().context("parsing OIDC discovery document")
}

#[derive(Debug, Clone)]
pub struct Pkce {
    pub verifier: String,
    pub challenge: String,
}

impl Pkce {
    pub fn generate() -> Self {
        let mut bytes = [0u8; 96];
        rand::rng().fill_bytes(&mut bytes);
        let verifier = URL_SAFE_NO_PAD.encode(bytes);
        let hash = Sha256::digest(verifier.as_bytes());
        let challenge = URL_SAFE_NO_PAD.encode(hash);
        Self {
            verifier,
            challenge,
        }
    }
}

pub fn random_state() -> String {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

pub fn build_authorization_url(
    cfg: &OidcConfig,
    client_id: &str,
    redirect_uri: &str,
    pkce: &Pkce,
    state: &str,
) -> Result<String> {
    let mut url = Url::parse(&cfg.authorization_endpoint).with_context(|| {
        format!(
            "parsing authorization endpoint {}",
            cfg.authorization_endpoint
        )
    })?;
    url.query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", client_id)
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("scope", "openid profile email")
        .append_pair("state", state)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256");
    Ok(url.to_string())
}

pub fn exchange_code(
    cfg: &OidcConfig,
    client_id: &str,
    redirect_uri: &str,
    code: &str,
    pkce: &Pkce,
) -> Result<Tokens> {
    let mut params = HashMap::new();
    params.insert("grant_type", "authorization_code");
    params.insert("client_id", client_id);
    params.insert("code", code);
    params.insert("redirect_uri", redirect_uri);
    params.insert("code_verifier", &pkce.verifier);

    let client = reqwest::blocking::Client::new();
    let resp = client
        .post(&cfg.token_endpoint)
        .form(&params)
        .send()
        .context("POST to token endpoint")?;

    if !resp.status().is_success() {
        #[derive(Debug, Deserialize)]
        struct OidcError {
            error: String,
            #[serde(default)]
            error_description: Option<String>,
        }

        let status = resp.status();
        let body = resp.text().context("reading token error response")?;
        let msg = serde_json::from_str::<OidcError>(&body)
            .map(|e| {
                let desc = e.error_description.as_deref().unwrap_or("no description");
                format!("{}: {}", e.error, desc)
            })
            .unwrap_or(body);
        anyhow::bail!("token exchange failed ({}): {msg}", status);
    }

    let token_resp: TokenResponse = resp.json().context("parsing token response")?;
    let expires_at = token_resp
        .expires_in
        .map(|s| Utc::now() + ChronoDuration::seconds(s as i64));

    Ok(Tokens {
        access_token: token_resp.access_token,
        refresh_token: token_resp.refresh_token,
        expires_at,
    })
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: Option<String>,
    expires_in: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_challenge_matches_verifier() {
        let pkce = Pkce::generate();
        assert_eq!(pkce.verifier.len(), 128);
        assert!(
            pkce.verifier
                .chars()
                .all(|c| matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '-' | '.' | '_' | '~')),
            "verifier contains characters outside the PKCE allowed set"
        );
        let expected_challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(pkce.verifier.as_bytes()));
        assert_eq!(pkce.challenge, expected_challenge);
    }

    #[test]
    fn pkce_generators_are_unique() {
        let a = Pkce::generate();
        let b = Pkce::generate();
        assert_ne!(a.verifier, b.verifier, "PKCE verifiers should be unique");
        assert_ne!(a.challenge, b.challenge, "PKCE challenges should be unique");
    }

    #[test]
    fn authorization_url_contains_required_params() {
        let cfg = OidcConfig {
            authorization_endpoint: "https://issuer.example.com/authorize".to_string(),
            token_endpoint: "https://issuer.example.com/token".to_string(),
        };
        let pkce = Pkce::generate();
        let state = random_state();
        let url = build_authorization_url(
            &cfg,
            "test-client-id",
            "http://localhost:8080/callback",
            &pkce,
            &state,
        )
        .expect("build_authorization_url should succeed");

        assert!(url.contains("response_type=code"), "missing response_type");
        assert!(
            url.contains("client_id=test-client-id"),
            "missing client_id"
        );
        assert!(url.contains("code_challenge="), "missing code_challenge");
        assert!(
            url.contains("code_challenge_method=S256"),
            "missing code_challenge_method"
        );
        assert!(url.contains(&format!("state={}", state)), "missing state");
    }

    #[test]
    fn random_state_is_unique_and_url_safe() {
        let a = random_state();
        let b = random_state();
        assert_ne!(a, b, "random states should be unique");
        assert!(
            a.chars()
                .all(|c| matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '-' | '_')),
            "state contains non-URL-safe characters"
        );
        assert!(
            b.chars()
                .all(|c| matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '-' | '_')),
            "state contains non-URL-safe characters"
        );
    }
}
