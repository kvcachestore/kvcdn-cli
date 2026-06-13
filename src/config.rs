#![allow(dead_code)]

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::env;

const DEFAULT_API_URL: &str = "https://api.kvcdn.example.com";
const DEFAULT_ISSUER_URL: &str = "https://id.kvcdn.example.com";
const DEFAULT_CLIENT_ID: &str = "kvcdn-cli";
const DEFAULT_PROJECT: &str = "default";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub api_url: String,
    pub issuer_url: String,
    pub client_id: String,
    pub default_project: String,
}

impl Config {
    pub fn load(
        cli_api_url: Option<String>,
        cli_issuer_url: Option<String>,
        cli_client_id: Option<String>,
        cli_default_project: Option<String>,
    ) -> Result<Self> {
        let file_cfg = Self::from_file()?;

        Ok(Self {
            api_url: cli_api_url
                .or_else(|| env::var("KVCDN_API_URL").ok())
                .or(file_cfg.as_ref().map(|c| c.api_url.clone()))
                .unwrap_or_else(|| DEFAULT_API_URL.to_string()),
            issuer_url: cli_issuer_url
                .or_else(|| env::var("KVCDN_ISSUER_URL").ok())
                .or(file_cfg.as_ref().map(|c| c.issuer_url.clone()))
                .unwrap_or_else(|| DEFAULT_ISSUER_URL.to_string()),
            client_id: cli_client_id
                .or_else(|| env::var("KVCDN_CLIENT_ID").ok())
                .or(file_cfg.as_ref().map(|c| c.client_id.clone()))
                .unwrap_or_else(|| DEFAULT_CLIENT_ID.to_string()),
            default_project: cli_default_project
                .or_else(|| env::var("KVCDN_DEFAULT_PROJECT").ok())
                .or(file_cfg.as_ref().map(|c| c.default_project.clone()))
                .unwrap_or_else(|| DEFAULT_PROJECT.to_string()),
        })
    }

    fn from_file() -> Result<Option<Self>> {
        let Some(config_dir) = dirs::config_dir() else {
            return Ok(None);
        };
        let path = config_dir.join("kvcdn").join("config.toml");
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        Ok(Some(toml::from_str(&text)?))
    }

    #[cfg(test)]
    pub fn from_env(
        api_url: Option<String>,
        issuer_url: Option<String>,
        client_id: Option<String>,
        default_project: Option<String>,
    ) -> Result<Self> {
        Ok(Self {
            api_url: api_url.unwrap_or_else(|| DEFAULT_API_URL.to_string()),
            issuer_url: issuer_url.unwrap_or_else(|| DEFAULT_ISSUER_URL.to_string()),
            client_id: client_id.unwrap_or_else(|| DEFAULT_CLIENT_ID.to_string()),
            default_project: default_project.unwrap_or_else(|| DEFAULT_PROJECT.to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_present() {
        let cfg = Config::from_env(None, None, None, None).unwrap();
        assert_eq!(cfg.api_url, "https://api.kvcdn.example.com");
        assert_eq!(cfg.issuer_url, "https://id.kvcdn.example.com");
        assert_eq!(cfg.client_id, "kvcdn-cli");
        assert_eq!(cfg.default_project, "default");
    }

    #[test]
    fn env_overrides_defaults() {
        let cfg = Config::from_env(
            Some("https://api.test".to_string()),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(cfg.api_url, "https://api.test");
    }
}
