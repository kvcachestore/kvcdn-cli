use crate::api::ApiClient;
use crate::config::Config;
use anyhow::{Context, Result};

pub fn run(args: crate::cli::DeleteArgs) -> Result<()> {
    let cfg = Config::load(
        args.api_url,
        args.issuer_url,
        args.client_id,
        None,
        args.api_key,
    )?;
    let project = args.project.unwrap_or(cfg.default_project.clone());

    if !args.yes {
        eprintln!(
            "Delete artifact {} from project {} at {}? [y/N]",
            args.artifact_id, project, cfg.api_url
        );
        let mut input = String::new();
        std::io::stdin()
            .read_line(&mut input)
            .context("failed to read confirmation")?;
        let input = input.trim().to_lowercase();
        if input != "y" && input != "yes" {
            println!("Delete cancelled.");
            return Ok(());
        }
    }

    let mut client = ApiClient::new(cfg)?;
    client
        .delete_artifact(&args.artifact_id, &project)
        .context("failed to delete artifact")?;
    println!(
        "Deleted artifact {} from project {}.",
        args.artifact_id, project
    );
    Ok(())
}
