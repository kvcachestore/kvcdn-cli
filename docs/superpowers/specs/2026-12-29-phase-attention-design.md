# Phase Attention (prefill/decode two-stage KV compression)

## Summary

Add `kvcdn phase-attn`, a training-free two-stage KV cache compression command
inspired by RocketKV (arXiv:2502.14051). Stage 1 uses prefill-phase observation
attention to permanently evict prompt KV tokens and writes a compacted raw `.kv`
artifact whose keys are re-rotated to dense positions `0..M-1`. Stage 2 uses
query-aware top-k sparse attention during continuation decode over the surviving
cache plus a dense recent tail. Sparse decode settings are persisted in the JSON
sidecar and automatically enabled by `kvcdn infer` for file inputs.

## Motivation

kvcdn already reuses prefill work through saved KV artifacts and offers
`quant` and `window` transforms. `window` only keeps a fixed positional pattern
and leaves RoPE positions inconsistent with the scalar continuation offset.
Phase Attention uses the model's own prefill-phase attention to keep the tokens
each context actually attends to, compacts their RoPE positions consistently,
and reduces per-step decode KV reads further through query-aware sparse
selection.

## Supported models

Implemented for RoPE adapters with manual matmul attention and GQA caches:
`LlamaForCausalLM` (including TinyLlama/Llama-3), `Qwen2ForCausalLM`, and
`Qwen3ForCausalLM`. Other architectures return a clear unsupported-model error.
Caches must have batch size 1 (the CLI batch size everywhere).

## CLI

```bash
kvcdn phase-attn \
  [--model Qwen/Qwen3-0.6B] [--revision REV] \
  [--context-file path.txt] [--question "..."] \
  [--budget 1024] [--obs-window 32] [--sinks 4] [--pool-kernel 7] \
  [--decode-top-k 512] [--recent-tail 64] [--page-size 16] \
  [--head-dim-ratio 0.25] [--n 32] \
  [--output out.phase.kv] [--device cpu|cuda|metal] [--format text|json]
```

- `--budget`: Stage-1 target number of surviving context tokens per layer
  (default 1024). Mandatory tokens are `sinks` leading tokens and the
  `obs_window` trailing observation tokens; if they exceed `budget`, all
  mandatory tokens are kept.
- `--obs-window`: trailing context tokens whose prefill queries score prefix
  positions (default 32). Must be smaller than the context token length.
- `--sinks`: leading tokens always kept per layer (default 4).
- `--pool-kernel`: 1D average-pooling kernel width over per-position scores
  (default 7; 1 disables pooling).
- `--decode-top-k`: Stage-2 dynamic token budget selected from pages before the
  recent tail (default `budget / 2`). Rounded up to whole pages.
- `--recent-tail`: trailing cache tokens always attended densely at decode
  (default 64). Also includes newly generated tokens once they fall in the tail.
- `--page-size`: key summary page size for min/max bounds (default 16).
- `--head-dim-ratio`: fraction of head dimensions used in approximate page
  scoring (default 0.25, range `(0, 1]`). Resolved to an integer count
  `head_dim_top_k = clamp(round(head_dim * ratio), 1, head_dim)` before saving.
- `--n`: number of greedy continuation tokens compared against full-KV
  continuation (default 32). Lossy compression is not certified token-exact;
  the command reports position-wise matches out of `n` and decoded strings.
- `--output`: default `<input-stem>.phase.kv` or `phase-attn.kv` under the
  current directory when no context file is given; `.kv` suffix enforced via
  `ensure_kv_extension`.

## Stage 1: prefill scoring, selection, and RoPE compaction

1. Prefill `ctx_tokens` once with observation score capture enabled.
   Each target attention module computes normal softmax probabilities and, when
   capture is active and `offset == 0` and `seq_len > 1`, slices observation
   query rows and prefix key columns `0..prefix_len` where
   `prefix_len = seq_len - min(obs_window, seq_len)`. It sums over observation
   queries and GQA query-head groups, producing `(1, num_kv_heads, prefix_len)`
   per layer, accumulated and drained via `CausalLM::take_prefill_kv_scores`.
2. For each layer independently, sum scores over KV heads for each prefix
   position, average-pool with `pool_kernel` (clamped window average), and choose
   top-ranked positions not already mandatory until reaching `budget` total
   survivors. Ties break by lower original position. Result indices are sorted
   ascending. Per-layer selection means different layers may keep different
   original positions, all having the same survivor count `M`.
3. Compact RoPE positions. Cached keys are already rotated at original positions
   `orig`. `RotaryEmbedding` (built from `model.rope_config()` and `kv_dtype`)
   gathers cos/sin rows for `orig`, rotates K by `(-sin_orig, cos_orig)` to strip
   original positions, then applies contiguous positions `0..M-1` from the
   contiguous cos/sin prefix. Values are sliced along dim 2 without modification.
   Compact positions make `start_offset = M` exact for all existing
   continuation and causal-mask code.
4. Write raw tensors with `transform_write::write_transformed_files` using
   `artifact_kind = "phase-attn"`, surviving count `M`, original prompt text, and
   layer-0 surviving token IDs in `tokens` (matching `window` convention).
   Afterwards set the new `phase` field on the sidecar via `read_meta` and
   `write_meta` before returning. No token-exact certificate is written.

## Stage 2: dynamic sparse decode

`CausalLM` gains default-off methods (existing adapters unaffected):

- `supports_phase_attention(&self) -> bool` (default `false`)
- `set_prefill_score_window(&mut self, window: usize) -> Result<()>` (default error)
- `take_prefill_kv_scores(&mut self) -> Result<Option<PrefillAttentionScores>>`
  (default `Ok(None)`). `PrefillAttentionScores` carries `prefix_len` and
  per-layer row-major `[kv_head][pos]` score vectors of length
  `num_kv_heads * prefix_len`.
- `set_sparse_decode(&mut self, config: Option<SparseDecodeConfig>) -> Result<()>`
  (default error). `SparseDecodeConfig { top_k, recent_tail, page_size, head_dim_top_k }`.

`SparseDecodeConfig` and `PhaseAttentionMeta` live in `src/models/phase.rs` and
are serde serializable. `PhaseAttentionMeta` records `version = 1`,
`original_num_tokens`, `budget`, `obs_window`, `sinks`, `pool_kernel`,
`positions_per_layer`, and `sparse_decode`.

`select_sparse_kv(q, k, v, cfg)` runs in attention `forward` only when sparse
decode is configured and `seq_len == 1` (single-token decode steps), after K/V
have been appended to the cache and before `repeat_kv`:

1. Let `S` be current cache length and `tail = min(recent_tail, S)`. The dynamic
   selection region is `0..(S - tail)`. Only complete pages of `page_size` inside
   this region participate: `avail_pages = (S - tail) / page_size` and
   `sel_pages = min(ceil(top_k / page_size), avail_pages)`. Because selection is
   disjoint from the recent tail, every KV group gets exactly
   `sel_pages * page_size + tail` tokens (minimum 1 when `S >= 1`, falling back
   to the newest token if both are zero).
2. Compute per-page elementwise `max` and `min` of K in F32 via
   `reshape` + `max_keepdim`/`min_keepdim` on axis 3. For each KV group `g`, sum
   query vectors over group heads to get `q_sum` and sum absolute query vectors
   to get `q_abs`. Pick the top `r` head dimensions by `q_abs` (ties by lower
   dimension index). Approximate page score is the sum over those `r` dimensions
   of `q_sum[d] * k_max[d]` when `q_sum[d] >= 0` and `q_sum[d] * k_min[d]`
   otherwise. This upper-bounds the group-summed query-key dot product on the
   selected dimensions.
3. Pick top `sel_pages` pages per group (ties by lower page index), convert to
   ascending token positions, and append the recent tail positions `S - tail..S`.
4. Gather each KV head's K and V rows with `index_select` along dim 2 and
   concatenate along head axis into `(1, num_kv_heads, sel_len, head_dim)`. The
   resident cache is never pruned during decode; generated tokens accumulate
   normally. Attention runs standard scaled dot-product softmax over the compact
   K/V without a causal mask (all selected indices are past positions and
   `seq_len == 1`). Multi-token continuation prompts (`seq_len > 1`) run normal
   dense attention over the compact cache with existing causal masks.

## `kvcdn infer` and loading

- When `args.input != "-"`, `infer::run` loads directly from the input path with
  `kv_io::load_kv` instead of copying bytes to a temp file without a sidecar.
- If the loaded `KVArtifact` has `phase: Some(meta)`, `infer` calls
  `model.set_sparse_decode(Some(meta.sparse_decode.clone()))` before
  continuation and errors clearly if the model family does not support sparse
  decode (or runs it only for supported families). Stdin input (`"-"`) has no
  sidecar and runs standard dense continuation over the compact cache, which is
  still self-consistent thanks to compact positions.
- Persisted sidecar `phase` is optional (`#[serde(default, skip_serializing_if =
  "Option::is_none")]`) so older sidecars deserialize unchanged.

Implementation note on Llama continuation: making multi-token prompts after a cached prefix
work on Llama also fixed two pre-existing bugs in `src/models/llama.rs`:
`build_causal_mask` produced `seq_len * seq_len` entries for a `(seq_len, seq_len +
index_pos)` shape with inverted keep/mask positions and an `F32` predicate that
candle CPU `where_cond` rejects. The mask now has shape `(seq_len, seq_len + index_pos)`
and a `U8` predicate (1 = mask future positions). Qwen2 also gained explicit
`rope_config()` and `kv_dtype()` overrides.

## Error handling and scope boundaries

- Clear error if model does not support phase attention, context is empty,
  `obs_window == 0` or `obs_window >= ctx_tokens.len()`, `page_size == 0`,
  `head_dim_ratio` not in `(0, 1]`, or `budget` covers all context tokens.
- `--budget` and `--obs-window` validated before prefill. `page_size > 0`
  guaranteed at config construction.
- Stage-1 output is raw (unquantized) KV; users can run `kvcdn quant` afterwards.
- Non-contiguous original RoPE distances are intentionally compacted to dense
  positions (Approach 1 trade-off approved by user).

## Testing

- Unit tests in `src/models/phase.rs`: average pooling, layer score aggregation
  over KV heads, mandatory sinks/tail preservation, budget clamping and
  deterministic ties, sparse K/V gather shape/dtype/disjointness and page
  preference for aligned query signals.
- Unit test in `src/models/rope.rs`: `reposition_keys` identity on contiguous
  `0..M` positions and roundtrip recovery of unrotated keys from gapped
  positions.
- Sidecar roundtrip test for `phase` metadata including legacy JSON default
  (`phase == None`).
- End-to-end run on locally cached `Qwen/Qwen2-0.5B-Instruct` and/or
  `Qwen/Qwen3-0.6B` verifying:
  1. `kvcdn phase-attn` writes a valid `.kv` artifact and sidecar and reports
     match counts against full-KV continuation.
  2. `kvcdn infer --input <artifact>.kv` loads the sidecar, enables sparse decode,
     and produces tokens.
- Standard checks: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test --workspace`.
