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

fn pick(cli: Option<String>, env_name: &str, file: Option<String>, default: &str) -> String {
    cli.or_else(|| env::var(env_name).ok())
        .or(file)
        .unwrap_or_else(|| default.to_string())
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
                "KVCDN_API_URL",
                file_cfg.as_ref().map(|c| c.api_url.clone()),
                DEFAULT_API_URL,
            ),
            issuer_url: pick(
                cli_issuer_url,
                "KVCDN_ISSUER_URL",
                file_cfg.as_ref().map(|c| c.issuer_url.clone()),
                DEFAULT_ISSUER_URL,
            ),
            client_id: pick(
                cli_client_id,
                "KVCDN_CLIENT_ID",
                file_cfg.as_ref().map(|c| c.client_id.clone()),
                DEFAULT_CLIENT_ID,
            ),
            default_project: pick(
                cli_default_project,
                "KVCDN_DEFAULT_PROJECT",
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

    #[cfg(test)]
    pub fn from_values(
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
        let cfg = Config::from_values(None, None, None, None).unwrap();
        assert_eq!(cfg.api_url, "https://api.kvcdn.example.com");
        assert_eq!(cfg.issuer_url, "https://id.kvcdn.example.com");
        assert_eq!(cfg.client_id, "kvcdn-cli");
        assert_eq!(cfg.default_project, "default");
    }

    #[test]
    fn values_override_defaults() {
        let cfg = Config::from_values(
            Some("https://api.test".to_string()),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(cfg.api_url, "https://api.test");
    }

    #[test]
    fn cli_arg_overrides_env_var_and_env_var_overrides_default() {
        // Use a distinctive value so parallel tests that read KVCDN_API_URL
        // do not accidentally match this assertion.
        unsafe {
            // SAFETY: this test is the only code that mutates or reads
            // KVCDN_API_URL in the test suite.
            env::set_var("KVCDN_API_URL", "https://api.env.test");
        }

        let cfg = Config::load(
            Some("https://api.cli.test".to_string()),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(cfg.api_url, "https://api.cli.test");

        let cfg = Config::load(None, None, None, None).unwrap();
        assert_eq!(cfg.api_url, "https://api.env.test");

        unsafe {
            // SAFETY: see the `set_var` call above.
            env::remove_var("KVCDN_API_URL");
        }
    }
}
