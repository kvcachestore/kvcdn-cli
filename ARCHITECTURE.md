# Architecture

kvcdn-cli is a single Rust binary crate (`kvcdn`) built on a library target (`src/lib.rs`).

## Layout

- `src/cli.rs` — clap argument structs and enums. One struct per subcommand.
- `src/main.rs` — entry point. Parses `Cli`, dispatches via a `match` to per-command `run` functions in `hosted::` / `local::`. Also owns telemetry emission (`telemetry::TelemetryEvent`).
- `src/core/` — shared, model-agnostic logic (artifact/cache primitives used by both local and hosted paths).
- `src/models/` — per-model adapters and the inference engine.
  - `mod.rs` — hub re-exporting the stable `CausalLM`/`KVCache` surface; adapters are `pub(crate)` modules.
  - `engine.rs` — model runtime (load weights, prefill, continuation).
  - One adapter file per architecture (llama, gemma, qwen, ...), plus `cache.rs`, `mapper.rs`, `registry.rs`, `rope.rs`.
- `src/local/` — local-only commands: verify, diag, benchmark, plot, quant, compress, map, delta, apply, audit, scrub, search, infer. `kv_io.rs` owns artifact serialization/deserialization; `search*.rs` own token-prefix matching.
- `src/hosted/` — hosted-service commands: login/logout, api-key, upload/list/download/delete, quota, whoami, search contract, admin. Talks to the KVCDN endpoint via `http.rs` (ureq/reqwest) with OIDC + API-key auth.
- `src/telemetry.rs` — anonymous telemetry event emission.

## Dispatch contract

`main.rs` parses args once into the `Cli` enum; each variant carries a typed args struct. A `match` maps the variant to either `local::*` or `hosted::*::run(args)`, which performs validation, execution, and (where relevant) telemetry. There is no global state; commands are stateless apart from on-disk artifacts and stored credentials.

## Artifacts

KV cache artifacts use the `.kv` extension. `src/local/kv_io.rs` is the single read/write path; both local commands and hosted upload/download go through it.
