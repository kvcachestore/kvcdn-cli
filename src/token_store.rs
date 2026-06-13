#![allow(dead_code)]

use crate::crypto::{self, Key};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tokens {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TokenMeta {
    pub expires_at: Option<DateTime<Utc>>,
}

pub struct TokenStore {
    base_dir: PathBuf,
}

impl TokenStore {
    pub fn new<P: AsRef<Path>>(base_dir: P) -> Self {
        Self {
            base_dir: base_dir.as_ref().to_path_buf(),
        }
    }

    pub fn default_dir() -> Result<PathBuf> {
        let config_dir = dirs::config_dir().context("could not determine config directory")?;
        Ok(config_dir.join("kvcdn"))
    }

    pub fn load(&self, key: &Key) -> Result<Option<Tokens>> {
        let path = self.base_dir.join("credentials.enc");
        if !path.exists() {
            return Ok(None);
        }
        let ciphertext = fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let plaintext = crypto::decrypt(&ciphertext, key)
            .context("failed to decrypt credentials")?;
        let tokens: Tokens = serde_json::from_slice(&plaintext)
            .context("failed to parse credentials")?;
        Ok(Some(tokens))
    }

    pub fn save(&self, tokens: &Tokens, key: &Key) -> Result<()> {
        fs::create_dir_all(&self.base_dir)?;
        let plaintext = serde_json::to_vec(tokens)?;
        let ciphertext = crypto::encrypt(&plaintext, key)?;
        let path = self.base_dir.join("credentials.enc");
        fs::write(&path, ciphertext)
            .with_context(|| format!("writing {}", path.display()))?;

        let meta = TokenMeta {
            expires_at: tokens.expires_at,
        };
        let meta_path = self.base_dir.join("credentials.json");
        fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)
            .with_context(|| format!("writing {}", meta_path.display()))?;
        Ok(())
    }

    pub fn delete(&self) -> Result<()> {
        let path = self.base_dir.join("credentials.enc");
        let meta_path = self.base_dir.join("credentials.json");
        if path.exists() {
            fs::remove_file(&path)?;
        }
        if meta_path.exists() {
            fs::remove_file(&meta_path)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_and_load_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let key = crate::crypto::random_key();
        let tokens = Tokens {
            access_token: "acc".to_string(),
            refresh_token: Some("ref".to_string()),
            expires_at: Some(Utc::now() + chrono::Duration::seconds(3600)),
        };
        let store = TokenStore::new(dir.path());
        store.save(&tokens, &key).unwrap();
        let loaded = store.load(&key).unwrap().unwrap();
        assert_eq!(loaded.access_token, "acc");
        assert_eq!(loaded.refresh_token, Some("ref".to_string()));
    }
}
