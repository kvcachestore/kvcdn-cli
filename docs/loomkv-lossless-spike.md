# Lossless artifact compression spike

Status: experimental. `kvcdn compress` requires `--experimental`.

## Decision

The LoomKV-style byte codec does **not** beat the trivial zstd baseline on the CLI's F16 artifacts, so it is not shipped as the default. `kvcdn compress` defaults to whole-artifact zstd; the reference codec remains available as `--codec loomkv-lite` for reproducibility only.

Important caveat: neither codec improves artifact **load latency**. zstd saves 8.3% of bytes at ~9x the load time; `loomkv-lite` saves no bytes on F16 and takes ~17.6x the load time. These are experimental representations, not a serving optimization. Do not claim goodput or TTFT gains from them.

Why the paper result does not transfer:

- LoomKV reports BF16 high-byte skew. The CLI writes F16 artifacts; the measured F16 tensors have no comparable low-entropy high byte, so the 3-bit codebook fell back to raw bytes for essentially all tensors.
- zstd compresses the same bytes generically and is simpler.
- Quantized U8 artifacts are deliberately out of scope and remain untouched.

## Size evidence

Measured with `stat -c '%s'`, zstd CLI defaults for the standalone baseline, and `kvcdn compress` for the artifact codecs.

| Artifact | Bytes | Ratio vs raw F16 |
|---|---:|---:|
| `kvstore/results/sample.kv` (F16) | 14,684,448 | 1.000 |
| `sample.kv.zst` (zstd CLI) | 13,440,326 | 0.915 |
| `sample.lossless.kv` (`loomkv-lite`) | 14,687,528 | 1.000 |
| `sample.q8.kv` (U8 quant) | 7,577,992 | 0.516 |
| `sample.q8.kv.zst` (zstd CLI baseline only) | 5,703,355 | 0.388 |
| `verify` artifact, 140 tokens, 28 layers (F16) | 16,060,712 | 1.000 |
| same artifact, `kvcdn compress --codec zstd` | 14,725,671 | 0.917 |
| same artifact, `kvcdn compress --codec loomkv-lite` | 16,063,792 | 1.000 |

The U8 zstd row is a measurement baseline only. The CLI does not apply either codec to quantized artifacts.

## Load-latency evidence

Release build, 10 repetitions per variant, median of `kv_io::load_kv` on CPU using the same disk-load path as `kvcdn benchmark --artifact`. Raw CSV: `docs/benchmarks/loomkv-load-latency.csv`.

| Variant | Bytes | Median load (s) | vs raw |
|---|---:|---:|---:|
| raw | 16,060,712 | 0.004632 | 1.00x |
| zstd | 14,725,671 | 0.041628 | 8.99x |
| loomkv-lite | 16,063,792 | 0.081325 | 17.56x |

The full `kvcdn benchmark --artifact` run on the raw artifact completed and is preserved at `docs/benchmarks/loomkv-cluster-raw.csv` (140 tokens, `artifact_load_s=0.00510`). The zstd full-benchmark runs were terminated by the harness before completion due to CPU contention; the focused load-latency test above isolates the metric this spike needs.

## Round-trip evidence

`cargo test --test lossless` passes 8 tests covering:

- F16 and BF16 byte-exact codec round trips.
- Payload digest mismatch rejection for both codecs.
- Compressed artifact write/read through `kv_io` with codec metadata in the certificate.
- Reference `loomkv-lite` artifact write/read byte-exact.
- Raw re-saves drop stale codec certificates.
- Unsupported F32 rejection.
- `compress` CLI default codec is zstd and requires `--experimental`.

Quant U8 artifacts are compressed by `--codec zstd` (the whole-artifact payload path), which preserves the `quantized=true` sidecar flag so dequantization is unchanged. `--codec loomkv-lite` still rejects quantized artifacts: re-encode a raw artifact instead.

## Reproduce

```bash
# Raw artifact from the cached model (CPU is intentional; this build has no CUDA support).
kvcdn verify \
  --model Qwen/Qwen3-0.6B \
  --kv-path raw.kv \
  --context-file context-short.txt \
  --n 4

# Lossless representations.
kvcdn compress --input raw.kv --output raw.zstd.kv --experimental
kvcdn compress --codec loomkv-lite --input raw.kv --output raw.loomkv.kv --experimental

# Focused load-latency comparison (release build recommended).
cargo test --release --test codec_load_bench -- --ignored --nocapture

# Full artifact benchmark (slow on CPU).
kvcdn benchmark --model Qwen/Qwen3-0.6B --artifact raw.kv --reps 1 --output bench-raw.csv
```

## Guardrails

- No serving goodput or TTFT claims are made here. This measures local artifact bytes and load time only.
- The artifact is self-describing: codec name, version, logical dtype, and payload digest live in the certificate.
- `quantized` stays `false`; lossless codecs never set it.
- Raw re-saves drop stale codec certificates instead of inheriting them.
- zstd payload digest is verified before decompression; a bad digest is rejected rather than yielding corrupt tensors.
