use crate::api::ApiClient;
use crate::config::Config;
use anyhow::{Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use std::fs::File;
use std::io::{BufWriter, Write};

pub fn run(args: crate::cli::DownloadArgs) -> Result<()> {
    let cfg = Config::load(
        args.api_url,
        args.issuer_url,
        args.client_id,
        args.org,
        args.project,
        args.api_key,
    )?;
    let org = cfg.default_org.clone();
    let project = cfg.default_project.clone();

    let mut client = ApiClient::new(cfg)?;
    let init = client
        .get_download_url(&args.artifact_id, &org, &project)
        .context("failed to initiate download")?;
    if init.artifact_id != args.artifact_id {
        anyhow::bail!(
            "backend returned unexpected artifact id {}",
            init.artifact_id
        );
    }

    let output_path = args.output.unwrap_or_else(|| args.artifact_id.clone());
    if std::path::Path::new(&output_path)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        anyhow::bail!(
            "output path must not contain parent-directory references (..), got: {output_path}"
        );
    }

    println!(
        "downloading {} from {} (org: {}, project: {})",
        args.artifact_id, init.download_url, org, project
    );

    let http = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;
    let resp = http
        .get(&init.download_url)
        .send()
        .context("download request failed")?;
    if !resp.status().is_success() {
        let text = resp.text().unwrap_or_default();
        anyhow::bail!("download failed: {}", text);
    }

    let total_size = resp
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok()?.parse::<u64>().ok())
        .unwrap_or(0);

    let pb = ProgressBar::new(total_size);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")?
            .progress_chars("#>-"),
    );

    let file =
        File::create(&output_path).with_context(|| format!("failed to create {output_path}"))?;
    let mut writer = BufWriter::new(file);

    let mut reader = pb.wrap_read(resp);
    std::io::copy(&mut reader, &mut writer).context("failed to stream download to disk")?;

    writer.flush().context("failed to flush download")?;
    pb.finish_with_message("download complete");

    println!("Downloaded {} to {}", args.artifact_id, output_path);
    Ok(())
}
