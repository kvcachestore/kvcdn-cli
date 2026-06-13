use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use anyhow::{Context, Result};
use rand::RngCore;
use std::fs;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

pub const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;

pub type Key = [u8; KEY_LEN];

pub fn random_key() -> Key {
    let mut key = [0u8; KEY_LEN];
    rand::rng().fill_bytes(&mut key);
    key
}

pub fn encrypt(plaintext: &[u8], key: &Key) -> Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| anyhow::anyhow!("invalid key length: {e}"))?;
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::rng().fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ciphertext = cipher
        .encrypt(nonce, plaintext)
        .map_err(|e| anyhow::anyhow!("encryption failed: {e}"))?;
    let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

pub fn decrypt(ciphertext: &[u8], key: &Key) -> Result<Vec<u8>> {
    if ciphertext.len() < NONCE_LEN {
        anyhow::bail!("ciphertext too short");
    }
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| anyhow::anyhow!("invalid key length: {e}"))?;
    let nonce = Nonce::from_slice(&ciphertext[..NONCE_LEN]);
    cipher
        .decrypt(nonce, &ciphertext[NONCE_LEN..])
        .map_err(|e| anyhow::anyhow!("decryption failed: {e}"))
}

pub fn load_or_create_key() -> Result<Key> {
    if let Some(key) = load_key_from_keyring()? {
        return Ok(key);
    }
    load_or_create_key_file()
}

fn load_key_from_keyring() -> Result<Option<Key>> {
    let entry = match keyring::Entry::new("kvcdn-cli", "encryption-key") {
        Ok(e) => e,
        Err(keyring::Error::NoEntry) => return Ok(None),
        Err(e) => return Err(anyhow::anyhow!("keyring error: {e}")),
    };
    match entry.get_password() {
        Ok(hex) => {
            let mut key = [0u8; KEY_LEN];
            if hex::decode_to_slice(&hex, &mut key).is_ok() {
                Ok(Some(key))
            } else {
                Ok(None)
            }
        }
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(anyhow::anyhow!("keyring error: {e}")),
    }
}

fn store_key_in_keyring(key: &Key) -> Result<()> {
    let entry = keyring::Entry::new("kvcdn-cli", "encryption-key")
        .map_err(|e| anyhow::anyhow!("keyring error: {e}"))?;
    let hex = hex::encode(key);
    entry
        .set_password(&hex)
        .map_err(|e| anyhow::anyhow!("keyring error: {e}"))?;
    Ok(())
}

fn load_or_create_key_file() -> Result<Key> {
    let path = key_file_path()?;
    if path.exists() {
        let hex = fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut key = [0u8; KEY_LEN];
        hex::decode_to_slice(hex.trim(), &mut key)
            .with_context(|| format!("decoding key from {}", path.display()))?;
        return Ok(key);
    }
    let key = random_key();
    fs::create_dir_all(path.parent().context("key file path has no parent")?)?;

    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts.open(&path)?;
    f.write_all(hex::encode(key).as_bytes())?;

    eprintln!("warning: OS keyring unavailable; encryption key stored in {} with 0600 permissions.", path.display());
    Ok(key)
}

fn key_file_path() -> Result<PathBuf> {
    let config_dir = dirs::config_dir().context("could not determine config directory")?;
    Ok(config_dir.join("kvcdn").join(".key"))
}

pub fn ensure_key_stored(key: &Key) -> Result<()> {
    match keyring::Entry::new("kvcdn-cli", "encryption-key") {
        Ok(entry) => {
            let hex = hex::encode(key);
            entry.set_password(&hex).map_err(|e| anyhow::anyhow!("keyring error: {e}"))?;
            Ok(())
        }
        Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(anyhow::anyhow!("keyring error: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let key = random_key();
        let plaintext = b"hello tokens";
        let ciphertext = encrypt(plaintext, &key).unwrap();
        assert_ne!(ciphertext, plaintext.to_vec());
        let decrypted = decrypt(&ciphertext, &key).unwrap();
        assert_eq!(decrypted, plaintext.to_vec());
    }

    #[test]
    fn decrypt_with_wrong_key_fails() {
        let key = random_key();
        let wrong_key = random_key();
        let plaintext = b"secret data";
        let ciphertext = encrypt(plaintext, &key).unwrap();
        assert!(decrypt(&ciphertext, &wrong_key).is_err());
    }

    #[test]
    fn decrypt_tampered_ciphertext_fails() {
        let key = random_key();
        let plaintext = b"secret data";
        let mut ciphertext = encrypt(plaintext, &key).unwrap();
        let last = ciphertext.len() - 1;
        ciphertext[last] ^= 0xff;
        assert!(decrypt(&ciphertext, &key).is_err());
    }

    #[test]
    fn round_trip_empty_plaintext() {
        let key = random_key();
        let plaintext: &[u8] = b"";
        let ciphertext = encrypt(plaintext, &key).unwrap();
        let decrypted = decrypt(&ciphertext, &key).unwrap();
        assert_eq!(decrypted, plaintext.to_vec());
    }
}
