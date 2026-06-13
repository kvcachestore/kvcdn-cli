use crate::callback_server::CallbackServer;
use crate::config::Config;
use crate::crypto;
use crate::oidc::{build_authorization_url, discover, exchange_code, random_state, Pkce};
use crate::token_store::TokenStore;
use anyhow::{Context, Result};
use std::process::Command;

pub fn run(args: crate::cli::LoginArgs) -> Result<()> {
    let cfg = Config::load(args.api_url, args.issuer_url, args.client_id, None)?;
    let oidc = discover(&cfg.issuer_url)?;

    let pkce = Pkce::generate();
    let state = random_state();
    let server = CallbackServer::start(&state)?;
    let redirect_uri = server.redirect_uri.clone();
    let auth_url = build_authorization_url(&oidc, &cfg.client_id, &redirect_uri, &pkce, &state)?;

    if args.no_browser {
        println!("Please open this URL in your browser:\n{auth_url}");
    } else {
        println!("Opening browser for login...");
        if open_browser(&auth_url).is_err() {
            eprintln!("warning: failed to open browser. Open this URL manually:\n{auth_url}");
        }
    }

    let code = server.wait().context("waiting for OIDC callback")?;
    let tokens = exchange_code(&oidc, &cfg.client_id, &redirect_uri, &code, &pkce)?;

    let key = crypto::load_or_create_key()?;
    let store_dir = TokenStore::default_dir()?;
    let store = TokenStore::new(&store_dir);
    store.save(&tokens, &key)?;
    crypto::ensure_key_stored(&key)?;

    println!("Login successful.");
    Ok(())
}

#[cfg(target_os = "macos")]
fn open_browser(url: &str) -> Result<()> {
    Command::new("open").arg(url).status().context("open browser")?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn open_browser(url: &str) -> Result<()> {
    Command::new("xdg-open").arg(url).status().context("open browser")?;
    Ok(())
}

#[cfg(target_os = "windows")]
fn open_browser(url: &str) -> Result<()> {
    Command::new("cmd")
        .args(["/C", "start", ""])
        .arg(url)
        .status()
        .context("open browser")?;
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn open_browser(_url: &str) -> Result<()> {
    anyhow::bail!("automatic browser open not supported on this platform")
}
