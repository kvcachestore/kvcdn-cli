# Phase Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `kvcdn phase-attn` with prefill-score KV eviction and query-aware sparse decode for Llama, Qwen2, and Qwen3 models, persisted in `.kv` sidecars and honored by `kvcdn infer`.

**Architecture:** New pure tensor/selection helpers and config types in `src/models/phase.rs`. Opt-in default methods on `CausalLM` implemented by Qwen2, Qwen3, and Llama adapters. New `src/local/phase_attn.rs` command writes compact re-positioned caches through `transform_write` and records `PhaseAttentionMeta` in `KVArtifact`. `kvcdn infer` loads sidecars directly for file paths and enables stored sparse decode config.

**Tech Stack:** Rust, clap, serde, anyhow, candle-core 0.10.2, candle-nn 0.10.2.

---

### Task 1: Core selection types and algorithms (`src/models/phase.rs`)

**Files:**
- Create: `src/models/phase.rs`
- Modify: `src/models/mod.rs` (register `pub mod phase;`, `pub use phase::{...};`, extend `CausalLM` with default methods and import `SparseDecodeConfig`)

- [x] **Step 1: Write failing unit tests in `src/models/phase.rs`**
  Test `average_pool_1d` values, `select_layer_indices` (mandatory sinks + obs tail + top-ranked scores summed across KV heads, budget clamp to mandatory length, deterministic tie-break, `prefix_len` boundary), and `select_sparse_kv` (shape `(1, n_kv, sel_len, D)` preserved dtype, disjoint pages plus recent tail, query-aligned group selects high-norm key page). Write minimal structs and function signatures so `cargo test phase` compiles with failing `unimplemented!()` or assertions, then run `cargo test --lib models::phase` expecting failures.

- [x] **Step 2: Implement pure helpers and `select_sparse_kv`**
  Types (all `pub`, `Clone`, `Debug`; configs also `Serialize, Deserialize, PartialEq`):

```rust
pub const PHASE_ARTIFACT_KIND: &str = "phase-attn";
pub const PHASE_META_VERSION: u32 = 1;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct SparseDecodeConfig {
    pub top_k: usize,
    pub recent_tail: usize,
    pub page_size: usize,      // > 0 validated at construction
    pub head_dim_top_k: usize, // >= 1
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct PhaseAttentionMeta {
    pub version: u32,
    pub original_num_tokens: usize,
    pub budget: usize,
    pub obs_window: usize,
    pub sinks: usize,
    pub pool_kernel: usize,
    pub positions_per_layer: Vec<Vec<usize>>,
    pub sparse_decode: SparseDecodeConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrefillAttentionScores {
    pub prefix_len: usize,
    /// One row-major `[kv_head][pos]` vector per layer, length `num_kv_heads * prefix_len`.
    pub per_layer: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseSelectParams {
    pub budget: usize,
    pub obs_window: usize,
    pub sinks: usize,
    pub pool_kernel: usize,
}

pub fn average_pool_1d(scores: &[f32], kernel: usize) -> Vec<f32>;
pub fn select_layer_indices(
    kv_scores_flat: &[f32],
    num_kv_heads: usize,
    prefix_len: usize,
    total_len: usize,
    params: &PhaseSelectParams,
) -> anyhow::Result<Vec<usize>>;
pub fn select_sparse_kv(
    q: &candle_core::Tensor,
    k: &candle_core::Tensor,
    v: &candle_core::Tensor,
    cfg: &SparseDecodeConfig,
) -> candle_core::Result<(candle_core::Tensor, candle_core::Tensor)>;
```

`average_pool_1d`: `kernel <= 1` returns copy; otherwise window radius `k/2`, mean over `start..end` clamped to slice bounds.
`select_layer_indices`: validate `kv_scores_flat.len() == num_kv_heads * prefix_len`, `prefix_len <= total_len`; sum across kv heads per position; pool; mandatory = `0..min(sinks, prefix_len)` union `prefix_len..total_len`; sort remaining by pooled score desc then index asc; take up to `budget.saturating_sub(mandatory.len())`; merge mandatory, dedup, sort ascending.
`select_sparse_kv`:
- Read `(1, n_kv, s, d) = k.dims4()` (bail if batch != 1), `l` from q, `h` from q; `group_size = h / n_kv`; `page = cfg.page_size.max(1)`; `r = cfg.head_dim_top_k.clamp(1, d)`.
- `tail = cfg.recent_tail.min(s)`; `prefix_s = s - tail`; `avail_pages = prefix_s / page`; `want_pages = if cfg.top_k == 0 { 0 } else { cfg.top_k.div_ceil(page) }`; `sel_pages = want_pages.min(avail_pages)`. If `sel_pages == 0 && tail == 0` push `(s-1)` only via tail fallback: set effective tail `tail_eff = if sel_pages == 0 && tail == 0 { 1 } else { tail }` and compute `prefix_s = s - tail_eff` first so indices never empty.
- Compute page max/min only when `sel_pages > 0`: `k_prefix = k.narrow(2, 0, avail_pages * page)?.to_dtype(DType::F32)?.reshape((1, n_kv, avail_pages, page, d))?`; `k_max = k_prefix.max_keepdim(D::Minus2)?.squeeze(3)?.to_vec4::<f32>()?[0].clone()` (each entry `(n_kv, avail_pages, D)` shaped Vec3? Note `to_vec4` on 4D `(1, n_kv, avail_pages, d)` returns Vec (batch) of Vec3 `(n_kv, avail_pages, d)`; index `[0]` once).
- `q_last`: `q.to_dtype(DType::F32)?.narrow(2, l - 1, 1)?.squeeze(2)?.to_vec3::<f32>()?[0].clone()` -> `Vec<Vec<f32>>` `[head][d]`.
- Per group `g`: compute `q_abs[d]`, `q_sum[d]` by summing over heads `g*group_size..(g+1)*group_size`; top `r` dims sorted by `q_abs` desc then dim asc; score each page `p` summing `q_sum[dim] * (if q_sum[dim] >= 0.0 { kmax } else { kmin })`; select top `sel_pages` pages sorted by score desc then page index asc. Build ascending token positions `p*page..(p+1)*page` (all `< prefix_s`) then extend `prefix_s..s`.
- Gather per group: build `idx_t = Tensor::from_vec(pos.iter().map(|&i| i as u32).collect::<Vec<_>>(), (len,), k.device())?`, `k.narrow(1, g, 1)?.index_select(&idx_t, 2)?`, same for v; `Tensor::cat(&k_parts, 1)` and `Tensor::cat(&v_parts, 1)`.

- [x] **Step 3: Add default `CausalLM` methods and re-exports in `src/models/mod.rs`**
  Add `pub mod phase;` (public so `local` and external callers can use types, or `pub(crate) mod phase` with `pub use`; choose `pub mod phase` and `pub use phase::{PhaseAttentionMeta, PrefillAttentionScores, SparseDecodeConfig, PHASE_ARTIFACT_KIND};`). On `CausalLM` add:
  - `fn supports_phase_attention(&self) -> bool { false }`
  - `fn set_prefill_score_window(&mut self, _window: usize) -> candle_core::Result<()> { candle_core::bail!("prefill attention scoring is not supported for this model family") }`
  - `fn take_prefill_kv_scores(&mut self) -> candle_core::Result<Option<PrefillAttentionScores>> { Ok(None) }`
  - `fn set_sparse_decode(&mut self, _config: Option<SparseDecodeConfig>) -> candle_core::Result<()> { candle_core::bail!("sparse decode is not supported for this model family") }`

- [x] **Step 4: Run tests and commit**
  `cargo test --lib models::phase` PASS. Commit `feat(models): add phase selection and sparse decode helpers`.

### Task 2: RoPE key repositioning (`src/models/rope.rs`)

**Files:**
- Modify: `src/models/rope.rs` (`RotaryEmbedding` method + unit tests)

- [x] **Step 1: Write failing tests**
  Build `RotaryEmbedding::new(8, 64, 10000.0, None, DType::F32, &Device::Cpu)`. With random/sequential K `(1, 2, 6, 8)`, check `reposition_keys(&k, &[0,1,2,3,4,5])` equals `k` (or close within 1e-4). Check gapped `orig = [1, 5, 9, 12]` recovers `apply(&stripped_at_orig, 0..4)` positions: build `k` by applying rope at orig positions to an unrotated base tensor `x_orig` (narrow slices stacked), then `reposition_keys` must equal `rope(x_compact_unrotated, cos[0..4], sin[0..4])`. Run test to confirm missing method failure.

- [x] **Step 2: Implement `pub fn reposition_keys(&self, k: &Tensor, orig_positions: &[u32]) -> Result<Tensor>`**
  `m = orig_positions.len()`; if 0 bail. `idx = Tensor::from_vec(orig_positions.to_vec(), (m,), k.device())?`; `cos_o = self.cos.index_select(&idx, 0)?`; `sin_o = self.sin.index_select(&idx, 0)?`; `neg_sin_o = sin_o.neg()?`; `unrot = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos_o, &neg_sin_o)?`; `cos_c = self.cos.narrow(0, 0, m)?`; `sin_c = self.sin.narrow(0, 0, m)?`; `candle_nn::rotary_emb::rope(&unrot.contiguous()?, &cos_c, &sin_c)`.

- [x] **Step 3: Run `cargo test --lib models::rope` and commit**
  Commit `feat(models): support re-embedding cache keys at dense positions`.

### Task 3: Adapter support in Qwen2, Qwen3, Llama

**Files:**
- Modify: `src/models/qwen2.rs`
- Modify: `src/models/qwen3.rs`
- Modify: `src/models/llama.rs`

- [x] **Step 1: Add per-attention fields and capture/sparse branches in each adapter**
  Fields on each attention struct: `prefill_score_window: usize`, `prefill_scores: Option<Tensor>`, `sparse_decode: Option<SparseDecodeConfig>`, initialized in `new`. In `clear_kv_cache` set `self.prefill_scores = None` (keep window/config). Add small accessor helpers on the attention or layer:
  `set_phase_options(&mut self, score_window: Option<usize>, sparse: Option<Option<SparseDecodeConfig>>)` or separate `set_prefill_score_window`, `set_sparse_decode`, and `take_prefill_scores(&mut self) -> Result<Option<Vec<f32>>>` (flattens stored `(1, n_kv, prefix)` F32 tensor with `.flatten_all()?.to_vec1::<f32>()` and resets to None).
  In Qwen2/Qwen3 `Qwen2Attention::forward` / Qwen3 equivalent, right after `let probs = ...softmax_last_dim(&scores)?;`:
  ```rust
  if self.prefill_score_window > 0 && offset == 0 && l > 1 {
      let obs = self.prefill_score_window.min(l);
      let prefix = l - obs;
      if prefix > 0 {
          let grouped = probs
              .to_dtype(DType::F32)?
              .narrow(2, l - obs, obs)?
              .narrow(3, 0, prefix)?
              .sum(2)? // (b, num_heads, prefix)
              .reshape((b, self.num_kv_heads, self.num_kv_groups, prefix))?
              .sum(2)?; // (b, num_kv_heads, prefix)
          self.prefill_scores = Some(match self.prefill_scores.take() {
              Some(prev) if prev.dim(2)? == prefix => prev.broadcast_add(&grouped)?,
              _ => grouped,
          });
      }
  }
  ```
  Before `repeat_kv` (using cache tensors `k_ref`/`v_ref` before shadowing):
  ```rust
  let (k_used, v_used) = match &self.sparse_decode {
      Some(cfg) if l == 1 => crate::models::phase::select_sparse_kv(&q, k_ref, v_ref, cfg)?,
      _ => (k_ref.clone(), v_ref.clone()),
  };
  let k = repeat_kv(k_used, self.num_kv_groups)?.contiguous()?;
  let v = repeat_kv(v_used, self.num_kv_groups)?.contiguous()?;
  ```
  In Llama `CausalSelfAttention::forward`: cache is `cache.kvs[block_idx]` after cat. Apply `select_sparse_kv` on `(&q, &k, &v)` before `repeat_kv` when `seq_len == 1` (`l` in llama is `seq_len`), then continue existing F32 conversion. Capture scores on `att` after softmax when `prefill_score_window > 0 && index_pos == 0 && seq_len > 1` using same formula (`n_rep = self.num_attention_heads / self.num_key_value_heads`, group axis 2 after reshape `(b_sz, num_key_value_heads, n_rep, prefix)`). Ensure `att` softmax is not consumed twice (`probs.matmul(&v)` uses a reference/borrow or clone appropriately). In llama also convert `q` passed to `select_sparse_kv` (llama `q` is F32 before matmul, fine).

- [x] **Step 2: Wire `CausalLM` impls and add Qwen2 `rope_config`/`kv_dtype`**
  On each `Model`/`Llama` struct add `pub(crate)` methods `set_prefill_score_window`, `take_prefill_kv_scores`, `set_sparse_decode` delegating to layers. Implement the four trait methods on `ModelForCausalLM` for Qwen2, Qwen3, Llama (`supports_phase_attention` returns `true`). For Qwen2 add `rope_config()` returning `RopeConfig { head_dim: self.base.config().head_dim(), rope_theta: self.base.config().rope_theta as f32, rope_scaling: None }` and `kv_dtype()` returning `self.base.dtype`. Verify Qwen3 and Llama already override `kv_dtype()` or default correctly (Qwen3 returns `self.base.dtype`; Llama returns `self.base.cache.cos.dtype()`).

- [x] **Step 3: Build and run adapter unit tests**
  Run `cargo test --lib models::` and `cargo check`. Commit `feat(models): wire phase scoring and sparse decode in Qwen2, Qwen3, and Llama`.

### Task 4: Sidecar `phase` field and `kvcdn infer` integration

**Files:**
- Modify: `src/local/kv_io/artifacts.rs` (`phase` field)
- Modify: all `KVArtifact { ... }` struct literals to include `phase: None` (`src/local/kv_io/load.rs`, `save.rs`, `transform_write.rs`, `audit.rs`, `benchmark.rs`, `map.rs`, `markers.rs`, `search.rs`, `src/hosted/prefix.rs`, `src/hosted/upload.rs`)
- Modify: `src/local/infer.rs`

- [x] **Step 1: Add field and fix struct literals via compiler errors**
  In `KVArtifact` add:
  ```rust
  /// Phase Attention compression and sparse decode settings, when present.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub phase: Option<crate::models::PhaseAttentionMeta>,
  ```
  Run `cargo check --all-targets` and add `phase: None` to every literal listed by compiler. Add sidecar roundtrip test in `artifacts.rs` (serialize/deserialize JSON with `phase` and legacy JSON without `phase` -> `None`).

- [x] **Step 2: Update `infer::run`**
  For `args.input != "-"`: call `kv_io::load_kv(&args.input, &bundle.device)` directly. For `args.input == "-"`: keep current temp-file byte load path (remove temp file after load as today). Extract `phase_cfg = artifact.phase.as_ref().map(|p| p.sparse_decode.clone())`; if `Some(cfg)`, call `bundle.model.set_sparse_decode(Some(cfg))?` before `set_kv_cache`. Do not use `unwrap_or(0)` on `dim(2)` for new code path (use `?`). Existing nonexistent-file test must still pass.

- [x] **Step 3: Run `cargo test --lib` and commit**
  Commit `feat(kv): persist phase settings in sidecars and honor them in infer`.

### Task 5: `kvcdn phase-attn` command, CLI registration, and docs

**Files:**
- Modify: `src/cli.rs` (`PhaseAttnArgs`)
- Create: `src/local/phase_attn.rs`
- Modify: `src/local/mod.rs`
- Modify: `src/main.rs` (import, `Cli::PhaseAttn`, `command_name`, dispatch)
- Modify: `README.md` (command bullet)
- Modify: `AGENTS.md` (note under Things that are easy to miss)

- [x] **Step 1: Add `PhaseAttnArgs` in `src/cli.rs`**
  Derive `clap::Parser, Debug`. Flatten `ModelSelection` and `ContextSource`. Fields: `output: Option<String>`, `budget: usize` (default 1024), `obs_window: usize` (default 32), `sinks: usize` (default 4), `pool_kernel: usize` (default 7), `decode_top_k: Option<usize>`, `recent_tail: usize` (default 64), `page_size: usize` (default 16), `head_dim_ratio: f32` (default 0.25), `n: usize` (default 32), `device: Option<candle_core::Device>` (with `parse_device` value parser), `format: String` (default `"text"`). Add a clap parse unit test in `src/local/phase_attn.rs` using `clap::Parser::try_parse_from(["phase-attn"])` and `from_arg_matches` or `PhaseAttnArgs::try_parse_from` (clap `Parser` derive implements `try_parse_from` directly).

- [x] **Step 2: Implement `src/local/phase_attn.rs`**
  Structure:
  - `PhaseSelectParams` validated first: `budget > 0`, `obs_window > 0`, `pool_kernel >= 1`, `page_size > 0`, `head_dim_ratio` finite in `(0.0, 1.0]`, `format` is `"text"` or `"json"`.
  - Load model on `args.device.unwrap_or_else(pick_device fallback CPU)` with `DType::F16` via `load_model_on` and `resolve_revision`. Check `model.supports_phase_attention()` and `model.rope_config()` is Some.
  - Read context (same fallback text as `verify` if no `--context-file`), `ctx_tokens = encode_for_cache`, `q_tokens = encode(&bundle.tokenizer, &question, false)`. Validate `ctx_tokens.len() > obs_window` and `budget < ctx_tokens.len()`.
  - `sparse_cfg = SparseDecodeConfig { top_k: args.decode_top_k.unwrap_or(args.budget / 2), recent_tail: args.recent_tail, page_size: args.page_size, head_dim_top_k: ((cfg.head_dim as f32 * args.head_dim_ratio).round() as usize).clamp(1, cfg.head_dim) }`.
  - Baseline prefill with capture: `clear_kv_cache`, `set_prefill_score_window(obs_window)`, `prefill(&mut bundle, &ctx_tokens)?`, `full_cache = get_kv_cache()`, `scores = take_prefill_kv_scores()` (bail if None or layer count mismatch), `set_prefill_score_window(0)`. Note `prefill` uses `bundle.device`; check `src/local/prefill.rs` calls `bundle.model.forward` and returns `get_kv_cache` after clearing? Read `src/local/prefill.rs` before using: if `prefill` clears cache itself that's fine, it does not clear `prefill_score_window`.
  - Baseline generation from full cache: `set_kv_cache(full_cache.clone())`, `let base_tokens = generate(&mut bundle, &q_tokens, ctx_tokens.len(), args.n)?` (sparse_decode is None by default on fresh model; also ensure `set_sparse_decode(None)`).
  - Per layer `l`: `positions_l = select_layer_indices(&scores.per_layer[l], num_kv_heads, scores.prefix_len, ctx_tokens.len(), &select_params)?` (scores only cover prefix `0..prefix_len`; mandatory obs tail is positions `prefix_len..ctx_tokens.len()`). Build slice tensor of V at positions and K re-rotated: slice K at `positions_l` via `Tensor::stack` of `k.get_on_dim(2, idx)?` along dim 2 (same pattern as `window_cache`), then `rotary.reposition_keys(&k_sliced, &orig_u32_positions)?`. Build `rotary` once via `RotaryEmbedding::from_config(&rope_cfg, ctx_tokens.len(), model.kv_dtype(), &bundle.device)?` (`max_pos = ctx_tokens.len()` suffices since all orig positions `< ctx_tokens.len()`). Slice V via `window_cache`-style helper for single-layer or a small `slice_layer_cache(k, v, indices)` helper. All layers produce same `m = positions_per_layer[0].len()` (assert equal or compute from layer 0). Store `positions_per_layer: Vec<Vec<usize>>`.
  - `comp_cache`: write to `output` via `transform_write::write_transformed_files` (`artifact_kind: PHASE_ARTIFACT_KIND.to_string()`, `quantized: false`, `num_tokens: m`, `prompt: Some(context.clone())`, `tokens`: layer-0 surviving original `ctx_tokens[idx]` values, `base_digest: None`, `inputs: &[]`). Ensure parent dir exists and output is not aliased to input (inputs empty is fine; refuse overwriting input if explicit output equals input context? Context is txt; output `.kv` distinct). Then update sidecar: `let mut meta = kv_io::read_meta(&output)?.context("missing sidecar after phase write")?; meta.phase = Some(phase_meta); kv_io::write_meta(&output, &meta)?;`
  - Compressed continuation: `bundle.model.set_kv_cache(comp_cache)?`, `bundle.model.set_sparse_decode(Some(sparse_cfg))?`, `b = generate(&mut bundle, &q_tokens, m, args.n)?`. Count position-wise matches `a.iter().zip(&b).filter(|(x,y)| x==y).count()`. Decode both token lists with `bundle.tokenizer.decode`. Print summary text or serde JSON (`model`, `path`, `original_tokens`, `kept_tokens`, `compression_ratio`, `nbytes`, `full_bytes`, `matched_tokens`, `n`, `baseline_tokens`, `phase_tokens`, `baseline_text`, `phase_text`). Do NOT write certificate. Return `Ok(())`.

- [x] **Step 3: Wire main.rs and docs**
  Add `PhaseAttn(PhaseAttnArgs)` doc comment "Two-stage prefill/decode Phase Attention KV compression.", `command_name` -> `"phase-attn"`, dispatch `local::phase_attn::run(args)`, import `PhaseAttnArgs`. Add README command bullet and AGENTS.md note. Run `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`. Commit `feat(cli): add kvcdn phase-attn two-stage compression command`.

### Task 6: End-to-end verification on cached checkpoints

**Files:** none (runtime verification only; clean temporary outputs afterwards)

- [x] **Step 1: Run phase-attn on cached Qwen2-0.5B-Instruct and Qwen3-0.6B**
  Build debug or release binary (`cargo build`) and run with `HF_HUB_OFFLINE=1`:
  `target/debug/kvcdn phase-attn --model Qwen/Qwen2-0.5B-Instruct --revision main --context-file tests/fixtures/context.txt --obs-window 16 --budget 32 --decode-top-k 16 --recent-tail 16 --n 16 --output /tmp/kvcdn-phase-test/q2.kv`
  (Fixture has ~63 words so around 80-100 tokens; verify token length first and adjust budgets if needed. If revision `main` mismatches cached snapshot revision resolution, omit `--revision` or use HF default resolution that works offline for `verify`.)
  Run `target/debug/kvcdn infer --model Qwen/Qwen2-0.5B-Instruct --input /tmp/kvcdn-phase-test/q2.kv --question "What is cached?" --n 8` and confirm it loads and outputs tokens.
- [x] **Step 2: Clean `/tmp/kvcdn-phase-test` and confirm `git status` is clean**

## Self-Review Notes

- Spec coverage: Stage-1 scoring/selection/compaction (Tasks 1-3, 5), Stage-2 sparse decode (Tasks 1, 3), sidecar persistence and `infer` integration (Task 4), CLI flags/output/docs (Task 5), tests and E2E (Tasks 1-6).
- Type consistency: `PrefillAttentionScores { prefix_len, per_layer }`, `SparseDecodeConfig` fields, `PhaseAttentionMeta` fields, and `reposition_keys` match across tasks.
- Raw K slicing before `reposition_keys`: `get_on_dim` + `Tensor::stack` returns `(B, n_kv, M, D)` which `candle_nn::rotary_emb::rope` consumes. Verify dtype of `self.cos`/`self.sin` matches K dtype (`RotaryEmbedding::from_config` built with `model.kv_dtype()`).
