use crate::api::{ApiClient, UploadMeta};
use crate::config::Config;
use crate::kv_io;
use anyhow::{Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;

pub fn run(args: crate::cli::UploadArgs) -> Result<()> {
    let cfg = Config::load(args.api_url, None, None, None)?;
    let project = args.project.unwrap_or(cfg.default_project.clone());
    let path = &args.path;

    let file = File::open(path).with_context(|| format!("failed to open {path}"))?;
    let size_bytes = fs::metadata(path)?.len();

    let mut reader = std::io::BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 { break; }
        hasher.update(&buf[..n]);
    }
    let sha256 = hex::encode(hasher.finalize());

    // Read artifact metadata to populate upload fields.
    let (_, artifact) = kv_io::load_kv(path, &crate::common::pick_device()?)?;

    let mut client = ApiClient::new(cfg)?;
    let meta = UploadMeta {
        name: args.name,
        size_bytes,
        sha256,
        dtype: artifact.dtype,
        num_tokens: artifact.num_tokens,
        num_layers: artifact.num_layers,
        quantized: artifact.quantized,
    };

    let init = client.init_upload(&project, &meta)?;
    println!("uploading to {}", init.upload_url);

    let file = File::open(path).with_context(|| format!("failed to re-open {path}"))?;
    let pb = ProgressBar::new(size_bytes);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")?
            .progress_chars("#>-"),
    );
    let reader = pb.wrap_read(file);

    let http = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;
    let resp = http
        .put(&init.upload_url)
        .header("Content-Length", size_bytes)
        .body(reqwest::blocking::Body::sized(reader, size_bytes))
        .send()
        .context("PUT artifact to upload URL")?;

    if !resp.status().is_success() {
        let text = resp.text().unwrap_or_default();
        anyhow::bail!("upload failed: {}", text);
    }

    pb.finish_with_message("upload complete");
    println!("Uploaded {} as artifact {}", args.path, init.artifact_id);
    Ok(())
}
