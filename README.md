# kvcdn-cli

Releasable command-line tool for KV-cache generation, verification, quantization, and hosted sharing for LLMs.

## Commands

- `kvcdn verify` — verify that loading a saved KV cache produces token-exact output.
- `kvcdn diag` — logits-level diagnostic comparing scratch vs. KV-cache paths.
- `kvcdn benchmark` — measure prefill vs. continuation speedup.
- `kvcdn plot` — summarize benchmark results.
- `kvcdn quant` — quantize a KV artifact and optionally run token-exact verification.
- `kvcdn login` — authenticate with the hosted service via OIDC.
- `kvcdn logout` — remove stored OIDC tokens and API key.
- `kvcdn api-key` — manage the stored KVCDN API key.
- `kvcdn upload` — upload a KV artifact to your hosted KVCDN endpoint.

## Local-only usage

No authentication is required for local generation, verification, quantization, or benchmarking.

## Hosted usage

Run `kvcdn login` to authenticate. Use `kvcdn api-key set <key>` to store an API key for non-interactive uploads. Use `kvcdn upload <artifact.kv> --name <name>` to store caches in your hosted KVCDN endpoint. Artifacts are private by default; pass `--visibility public` to make an artifact fetchable without authentication.

## License

This project is licensed under the [kvcdn-cli Source-Available License](LICENSE).

The Software is provided for personal, educational, research, and non-commercial
evaluation purposes only. All commercial use and all commercial derivative works
based on this source code are strictly prohibited. You may not sell, offer as a
service, or incorporate this Software or any derivative work into a commercial
product or business operation. See the full license text for details.

## Local Kubernetes stack

A self-contained local stack is available under `deploy/local/` for development and integration testing:

```bash
cargo test
cd backend && npm test && cd ..
./scripts/e2e-local.sh
```

This creates a `kind` cluster with a local registry, deploys MinIO and the kvcdn API, and runs an automated `login` + `upload` end-to-end test. See `deploy/local/README.md` for manual steps and troubleshooting.

## Model support

`--model` accepts any Hugging Face model identifier. The loader inspects the model's `config.json` `architectures` field and dispatches to a matching adapter.

Currently supported architectures:

- `LlamaForCausalLM` (and Llama-3.1/3.2 fine-tunes)
- `MistralForCausalLM` / `MixtralForCausalLM`
- `YiForCausalLM`
- `Qwen3ForCausalLM`

Known unsupported families (open an issue on GitHub to request them):

- Gemma / Gemma 2
- GLM / ChatGLM
- Kimi / Moonshot / Moonlight
- Mamba / RWKV / state-space models
- Nemotron
- Phi / Phi-3 / Phi-4
- GPT-NeoX / GPT-2 / Bloom

Adding a new family only requires implementing the `CausalLM` trait in `src/models/` and registering it in `src/models/registry.rs`.

## Example usage

Verify that a saved KV cache produces token-exact output:

```bash
kvcdn verify --kv-path context.kv \
             --context-file context.txt \
             --question "What is the main point?"
```

Benchmark full-prefill cost against one resident-KV continuation step and write a CSV:

```bash
kvcdn benchmark --lengths 128,256,512 --reps 10 --output bench.csv
kvcdn plot --csv-path bench.csv --model Qwen/Qwen3-0.6B
```

`plot` produces an 840x600 PNG named `kvcdn_plot_<model>_<timestamp>.png` with log-log axes showing the break-even reuse count.

Quantize a KV artifact with a target dequantization dtype and verify continuation accuracy:

```bash
kvcdn quant --context-file context.txt --question "What is the main point?" \
            --target-dtype F32 --verify
```

## Build

```bash
# Local debug build
cargo build

# Local release build
cargo build --release

# Reproducible containerized release build (exports to ./dist/)
./scripts/build-release.sh
```

The Dagger pipeline runs lint checks, tests, then builds and strips an
x86-64 Linux binary, packaging it as `dist/kvcdn-x86_64-unknown-linux-gnu.tar.gz`.

## License

See upstream repository for licensing terms.
