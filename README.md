# kvcdn-cli

Releasable command-line tool for KV-cache generation, verification, quantization, and hosted sharing for LLMs.

## Commands

- `kvcdn verify` — verify that loading a saved KV cache produces token-exact output.
- `kvcdn diag` — logits-level diagnostic comparing scratch vs. KV-cache paths.
- `kvcdn benchmark` — measure prefill vs. continuation speedup.
- `kvcdn plot` — summarize benchmark results.
- `kvcdn quant` — quantize a KV artifact and verify continuation accuracy.
- `kvcdn login` — authenticate with the hosted service via OIDC.
- `kvcdn upload` — upload a KV artifact to your private hosted endpoint.

## Local-only usage

No authentication is required for local generation, verification, quantization, or benchmarking.

## Hosted usage

Run `kvcdn login` to authenticate. Use `kvcdn upload <artifact.kv> --name <name>` to store caches in your private hosted endpoint.

## Local Kubernetes stack

A self-contained local stack is available under `deploy/local/` for development and integration testing:

```bash
cargo test
cd backend && npm test && cd ..
./scripts/e2e-local.sh
```

This creates a `kind` cluster with a local registry, deploys MinIO and the kvcdn API, and runs an automated `login` + `upload` end-to-end test. See `deploy/local/README.md` for manual steps and troubleshooting.

## Build

```bash
cargo build --release
```

## License

See upstream repository for licensing terms.
