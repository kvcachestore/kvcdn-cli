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

fn pick(cli: Option<String>, env: Option<String>, file: Option<String>, default: &str) -> String {
    cli.or(env).or(file).unwrap_or_else(|| default.to_string())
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
            api_url: pick(
                cli_api_url,
                env::var("KVCDN_API_URL").ok(),
                file_cfg.as_ref().map(|c| c.api_url.clone()),
                DEFAULT_API_URL,
            ),
            issuer_url: pick(
                cli_issuer_url,
                env::var("KVCDN_ISSUER_URL").ok(),
                file_cfg.as_ref().map(|c| c.issuer_url.clone()),
                DEFAULT_ISSUER_URL,
            ),
            client_id: pick(
                cli_client_id,
                env::var("KVCDN_CLIENT_ID").ok(),
                file_cfg.as_ref().map(|c| c.client_id.clone()),
                DEFAULT_CLIENT_ID,
            ),
            default_project: pick(
                cli_default_project,
                env::var("KVCDN_DEFAULT_PROJECT").ok(),
                file_cfg.as_ref().map(|c| c.default_project.clone()),
                DEFAULT_PROJECT,
            ),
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

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_uses_default_when_no_override() {
        assert_eq!(pick(None, None, None, DEFAULT_API_URL), DEFAULT_API_URL);
    }

    #[test]
    fn pick_uses_file_over_default() {
        assert_eq!(
            pick(None, None, Some("https://api.file.test".to_string()), DEFAULT_API_URL),
            "https://api.file.test"
        );
    }

    #[test]
    fn pick_uses_env_over_file() {
        assert_eq!(
            pick(
                None,
                Some("https://api.env.test".to_string()),
                Some("https://api.file.test".to_string()),
                DEFAULT_API_URL,
            ),
            "https://api.env.test"
        );
    }

    #[test]
    fn pick_uses_cli_over_env() {
        assert_eq!(
            pick(
                Some("https://api.cli.test".to_string()),
                Some("https://api.env.test".to_string()),
                None,
                DEFAULT_API_URL,
            ),
            "https://api.cli.test"
        );
    }

    #[test]
    fn pick_uses_cli_over_env_over_file_over_default() {
        assert_eq!(
            pick(
                Some("https://api.cli.test".to_string()),
                Some("https://api.env.test".to_string()),
                Some("https://api.file.test".to_string()),
                DEFAULT_API_URL,
            ),
            "https://api.cli.test"
        );
        assert_eq!(
            pick(
                None,
                Some("https://api.env.test".to_string()),
                Some("https://api.file.test".to_string()),
                DEFAULT_API_URL,
            ),
            "https://api.env.test"
        );
        assert_eq!(
            pick(None, None, Some("https://api.file.test".to_string()), DEFAULT_API_URL),
            "https://api.file.test"
        );
        assert_eq!(pick(None, None, None, DEFAULT_API_URL), DEFAULT_API_URL);
    }
}
