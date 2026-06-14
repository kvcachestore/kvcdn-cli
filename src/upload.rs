use crate::api::{ApiClient, UploadMeta};
use crate::config::Config;
use crate::kv_io;
use anyhow::{Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek};

pub fn run(args: crate::cli::UploadArgs) -> Result<()> {
    let cfg = Config::load(
        args.api_url,
        args.issuer_url,
        args.client_id,
        None,
        args.api_key,
    )?;
    let _project = args.project.unwrap_or(cfg.default_project.clone());
    let path = &args.path;

    // Read artifact metadata, then hash and upload the file using a single handle.
    let artifact = kv_io::read_kv_metadata(path)
        .with_context(|| format!("failed to read artifact metadata from {path}"))?;

    let mut file = File::open(path).with_context(|| format!("failed to open {path}"))?;
    let size_bytes = file
        .metadata()
        .with_context(|| format!("failed to read metadata for {path}"))?
        .len();

    let sha256 = {
        let mut reader = std::io::BufReader::new(&file);
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = reader
                .read(&mut buf)
                .with_context(|| format!("failed to read {path} while hashing"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hex::encode(hasher.finalize())
    };

    let meta = UploadMeta {
        model_name: args.name,
        dtype: artifact.dtype,
        num_tokens: artifact.num_tokens,
        visibility: Some(args.visibility),
        size_bytes: Some(size_bytes),
        checksum: Some(sha256.clone()),
    };

    let mut client = ApiClient::new(cfg)?;
    let init = client
        .init_upload(&meta)
        .context("failed to initiate upload")?;
    println!("uploading to {}", init.url);

    file.rewind()
        .with_context(|| format!("failed to rewind {path}"))?;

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
    let resp = match http
        .put(&init.url)
        .body(reqwest::blocking::Body::sized(reader, size_bytes))
        .send()
    {
        Ok(r) => r,
        Err(e) => {
            pb.abandon_with_message("upload failed");
            return Err(e).context("failed to upload artifact");
        }
    };

    if !resp.status().is_success() {
        let text = resp.text().unwrap_or_default();
        pb.abandon_with_message("upload failed");
        anyhow::bail!("upload failed: {}", text);
    }

    pb.finish_with_message("upload complete");
    println!("uploaded {}; confirming with portal", args.path);

    let _confirm = client
        .confirm_upload(&init.artifact_id, Some(size_bytes), Some(&sha256))
        .context("failed to confirm upload")?;

    println!("Uploaded {} as artifact {}", args.path, init.artifact_id);
    Ok(())
}
