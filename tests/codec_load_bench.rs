//! Focused artifact-load latency comparison for the lossless codec spike.
//!
//! Run with:
//!   cargo test --test codec_load_bench -- --ignored --nocapture
//!
//! Set KVCDN_BENCH_RAW / KVCDN_BENCH_ZSTD to point at real artifacts. The
//! defaults match the artifacts generated in the spike workspace.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use candle_core::Device;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

fn time_load(path: &Path, reps: usize) -> Result<f64> {
    let device = Device::Cpu;
    let _ = kvcdn::local::kv_io::load_kv(path, &device)?; // warmup
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        let _ = kvcdn::local::kv_io::load_kv(path, &device)?;
        times.push(start.elapsed().as_secs_f64());
    }
    Ok(median(times))
}

#[test]
#[ignore = "manual benchmark over generated artifacts"]
fn codec_load_latency() -> Result<()> {
    let raw = std::env::var("KVCDN_BENCH_RAW")
        .unwrap_or_else(|_| "/var/home/a/.tmp/opencode/loomkv/raw.kv".to_string());
    let zstd = std::env::var("KVCDN_BENCH_ZSTD")
        .unwrap_or_else(|_| "/var/home/a/.tmp/opencode/loomkv/raw.zstd.kv".to_string());
    let loomkv = std::env::var("KVCDN_BENCH_LOOMKV")
        .unwrap_or_else(|_| "/var/home/a/.tmp/opencode/loomkv/raw.loomkv.kv".to_string());
    let reps = std::env::var("KVCDN_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    let raw_path = Path::new(&raw);
    let zstd_path = Path::new(&zstd);
    let loomkv_path = Path::new(&loomkv);
    let raw_s = time_load(raw_path, reps)?;
    let zstd_s = time_load(zstd_path, reps)?;
    let loomkv_s = time_load(loomkv_path, reps)?;

    println!("artifact_load_latency,reps={reps}");
    println!("raw,{},{:.6}", raw_path.metadata()?.len(), raw_s);
    println!("zstd,{},{:.6}", zstd_path.metadata()?.len(), zstd_s);
    println!(
        "loomkv-lite,{},{:.6}",
        loomkv_path.metadata()?.len(),
        loomkv_s
    );
    println!("zstd_over_raw,{:.2}x", zstd_s / raw_s.max(f64::EPSILON));
    println!("loomkv_over_raw,{:.2}x", loomkv_s / raw_s.max(f64::EPSILON));
    Ok(())
}
