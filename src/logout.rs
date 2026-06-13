use crate::token_store::TokenStore;
use anyhow::Result;

pub fn run(_args: crate::cli::LogoutArgs) -> Result<()> {
    let dir = TokenStore::default_dir()?;
    let store = TokenStore::new(&dir);
    store.delete()?;
    println!("Logged out.");
    Ok(())
}
