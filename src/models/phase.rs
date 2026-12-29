//! Phase Attention selection algorithms and sparse decode settings.

use candle_core::{DType, Result, Tensor};
use serde::{Deserialize, Serialize};

/// Artifact kind recorded in sidecars for Phase Attention caches.
pub const PHASE_ARTIFACT_KIND: &str = "phase-attn";
/// Version of the `phase` sidecar metadata schema.
pub const PHASE_META_VERSION: u32 = 1;

/// Decode-time query-aware sparse attention settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SparseDecodeConfig {
    /// Target number of dynamically selected tokens per KV group, excluding the recent tail.
    pub top_k: usize,
    /// Number of trailing cache tokens always attended densely.
    pub recent_tail: usize,
    /// Page size used for key min/max summaries. Must be positive.
    pub page_size: usize,
    /// Number of head dimensions used for approximate page scoring. Must be at least 1.
    pub head_dim_top_k: usize,
}

/// Stage-1 and Stage-2 parameters persisted alongside a Phase Attention artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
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

/// Per-layer observation-window attention scores aggregated over GQA groups.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillAttentionScores {
    /// Number of leading prompt positions scored (positions `0..prefix_len`).
    pub prefix_len: usize,
    /// One row-major `[kv_head][pos]` vector per layer of length `num_kv_heads * prefix_len`.
    pub per_layer: Vec<Vec<f32>>,
}

/// Parameters for per-layer Stage-1 token selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseSelectParams {
    pub budget: usize,
    pub obs_window: usize,
    pub sinks: usize,
    pub pool_kernel: usize,
}

/// Average-pool a 1D score series with a centered window of `kernel` elements.
pub fn average_pool_1d(scores: &[f32], kernel: usize) -> Vec<f32> {
    if kernel <= 1 || scores.is_empty() {
        return scores.to_vec();
    }
    let left = (kernel - 1) / 2;
    let right = kernel / 2;
    (0..scores.len())
        .map(|i| {
            let start = i.saturating_sub(left);
            let end = (i + right + 1).min(scores.len());
            scores[start..end].iter().sum::<f32>() / (end - start) as f32
        })
        .collect()
}

/// Select original token positions for one layer from per-KV-head prefix scores.
///
/// The first `sinks` positions and all positions in `prefix_len..total_len` are
/// always kept. Remaining budget slots go to the highest pooled scores.
pub fn select_layer_indices(
    kv_scores_flat: &[f32],
    num_kv_heads: usize,
    prefix_len: usize,
    total_len: usize,
    params: &PhaseSelectParams,
) -> candle_core::Result<Vec<usize>> {
    if num_kv_heads == 0
        || prefix_len > total_len
        || kv_scores_flat.len() != num_kv_heads * prefix_len
    {
        candle_core::bail!(
            "invalid phase score shape: got {} scores for {} kv heads and prefix length {prefix_len} (total {total_len})",
            kv_scores_flat.len(),
            num_kv_heads
        );
    }

    let mut per_pos = vec![0.0f32; prefix_len];
    for head in 0..num_kv_heads {
        for (pos, value) in kv_scores_flat[head * prefix_len..(head + 1) * prefix_len]
            .iter()
            .enumerate()
        {
            per_pos[pos] += value;
        }
    }
    let pooled = average_pool_1d(&per_pos, params.pool_kernel);

    let mut mandatory = vec![false; total_len];
    for flag in mandatory.iter_mut().take(params.sinks.min(prefix_len)) {
        *flag = true;
    }
    for flag in &mut mandatory[prefix_len..total_len] {
        *flag = true;
    }
    let mandatory_count = mandatory.iter().filter(|&&keep| keep).count();

    let mut candidates: Vec<usize> = (0..prefix_len).filter(|&pos| !mandatory[pos]).collect();
    candidates.sort_by(|&a, &b| pooled[b].total_cmp(&pooled[a]).then_with(|| a.cmp(&b)));
    candidates.truncate(params.budget.saturating_sub(mandatory_count));

    let mut out: Vec<usize> = (0..total_len)
        .filter(|&pos| mandatory[pos])
        .chain(candidates)
        .collect();
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Accumulate GQA-grouped observation-window softmax attention over prefix keys.
///
/// Only captures prefill passes from `offset == 0` with batch 1 and `seq_len > 1`
/// and a nonzero `window`. `probs` has shape `(1, num_heads, seq_len, kv_len)` and
/// `num_kv_groups` is `num_heads / num_kv_heads`. Stored values are row-major
/// `[kv_head][pos]` of length `num_kv_heads * prefix_len`.
pub fn accumulate_observation_scores(
    stored: &mut Option<Vec<f32>>,
    probs: &Tensor,
    offset: usize,
    window: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
) -> Result<()> {
    if window == 0 || offset != 0 {
        return Ok(());
    }
    let (b, h, l, kv_len) = probs.dims4()?;
    if b != 1 || h != num_kv_heads * num_kv_groups || l <= 1 {
        return Ok(());
    }
    let obs = window.min(l);
    let prefix = l - obs;
    if prefix == 0 {
        return Ok(());
    }
    let flat = probs
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if flat.len() != h * l * kv_len {
        candle_core::bail!(
            "unexpected probability buffer length {} for shape {:?}",
            flat.len(),
            probs.shape()
        );
    }
    let mut acc = vec![0.0f32; num_kv_heads * prefix];
    for group in 0..num_kv_heads {
        for q in (l - obs)..l {
            for g in 0..num_kv_groups {
                let head = group * num_kv_groups + g;
                let row_start = (q * h + head) * kv_len;
                for pos in 0..prefix {
                    acc[group * prefix + pos] += flat[row_start + pos];
                }
            }
        }
    }
    *stored = Some(match stored.take() {
        Some(mut prev) if prev.len() == acc.len() => {
            for (dst, src) in prev.iter_mut().zip(acc) {
                *dst += src;
            }
            prev
        }
        _ => acc,
    });
    Ok(())
}

/// Drain a layer's accumulated row-major `[kv_head][pos]` scores.
pub fn drain_layer_scores(stored: &mut Option<Vec<f32>>) -> Result<Option<Vec<f32>>> {
    Ok(stored.take())
}

/// Gather per-KV-group top-k dynamic pages plus the dense recent tail before `repeat_kv`.
///
/// Only complete pages inside `0..(S - recent_tail)` are eligible, so every KV
/// head receives the same gathered sequence length. Returns `(K_sel, V_sel)` of
/// shape `(1, num_kv_heads, sel_len, head_dim)` in the input cache dtype.
pub fn select_sparse_kv(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cfg: &SparseDecodeConfig,
) -> Result<(Tensor, Tensor)> {
    let (b, h, l, d) = q.dims4()?;
    let (kb, n_kv, s, kd) = k.dims4()?;
    if b != 1 || kb != 1 || n_kv == 0 || h % n_kv != 0 || l == 0 || s == 0 || d != kd {
        candle_core::bail!(
            "unsupported sparse decode tensor shapes: q={:?}, k={:?}",
            q.shape(),
            k.shape()
        );
    }

    let group_size = h / n_kv;
    let page = cfg.page_size.max(1);
    let r = cfg.head_dim_top_k.clamp(1, d);
    let mut tail = cfg.recent_tail.min(s);
    let want_pages = if cfg.top_k == 0 {
        0
    } else {
        cfg.top_k.div_ceil(page)
    };
    let mut prefix_s = s - tail;
    let mut avail_pages = prefix_s / page;
    let mut sel_pages = want_pages.min(avail_pages);
    if sel_pages == 0 && tail == 0 {
        tail = 1;
        prefix_s = s - tail;
        avail_pages = prefix_s / page;
    }
    sel_pages = want_pages.min(avail_pages);

    let (k_max, k_min) = if sel_pages > 0 {
        let k_prefix = k
            .narrow(2, 0, avail_pages * page)?
            .to_dtype(DType::F32)?
            .reshape((1, n_kv, avail_pages, page, d))?;
        let k_max = k_prefix
            .max_keepdim(candle_core::D::Minus2)?
            .squeeze(3)?
            .squeeze(0)?
            .to_vec3::<f32>()?;
        let k_min = k_prefix
            .min_keepdim(candle_core::D::Minus2)?
            .squeeze(3)?
            .squeeze(0)?
            .to_vec3::<f32>()?;
        (k_max, k_min)
    } else {
        (Vec::new(), Vec::new())
    };

    let q_last = q
        .to_dtype(DType::F32)?
        .narrow(2, l - 1, 1)?
        .squeeze(2)?
        .to_vec3::<f32>()?
        .into_iter()
        .next()
        .ok_or_else(|| candle_core::Error::Msg("empty query batch".to_string()))?;

    let mut k_parts = Vec::with_capacity(n_kv);
    let mut v_parts = Vec::with_capacity(n_kv);
    for group in 0..n_kv {
        let positions: Vec<u32> = if sel_pages > 0 {
            let mut q_abs = vec![0.0f32; d];
            let mut q_sum = vec![0.0f32; d];
            for head_q in q_last
                .iter()
                .take((group + 1) * group_size)
                .skip(group * group_size)
            {
                for (dim, &val) in head_q.iter().take(d).enumerate() {
                    q_abs[dim] += val.abs();
                    q_sum[dim] += val;
                }
            }
            let mut dims: Vec<usize> = (0..d).collect();
            dims.sort_by(|&a, &b| q_abs[b].total_cmp(&q_abs[a]).then_with(|| a.cmp(&b)));
            dims.truncate(r);

            let mut page_scores: Vec<(usize, f32)> = (0..avail_pages)
                .map(|p| {
                    let score: f32 = dims
                        .iter()
                        .map(|&dim| {
                            let bound = if q_sum[dim] >= 0.0 {
                                k_max[group][p][dim]
                            } else {
                                k_min[group][p][dim]
                            };
                            q_sum[dim] * bound
                        })
                        .sum();
                    (p, score)
                })
                .collect();
            page_scores.sort_by(|&(pa, sa), &(pb, sb)| sb.total_cmp(&sa).then_with(|| pa.cmp(&pb)));
            page_scores.truncate(sel_pages);
            page_scores.sort_by_key(|&(p, _)| p);

            let mut idx = Vec::with_capacity(sel_pages * page + tail);
            for (p, _) in page_scores {
                for t in (p * page)..((p + 1) * page) {
                    idx.push(t as u32);
                }
            }
            for t in prefix_s..s {
                idx.push(t as u32);
            }
            idx
        } else {
            (prefix_s..s).map(|t| t as u32).collect()
        };

        let pos_len = positions.len();
        let idx_t = Tensor::from_vec(positions, (pos_len,), k.device())?;
        k_parts.push(
            k.narrow(1, group, 1)?
                .contiguous()?
                .index_select(&idx_t, 2)?,
        );
        v_parts.push(
            v.narrow(1, group, 1)?
                .contiguous()?
                .index_select(&idx_t, 2)?,
        );
    }
    let k_refs: Vec<&Tensor> = k_parts.iter().collect();
    let v_refs: Vec<&Tensor> = v_parts.iter().collect();
    Ok((Tensor::cat(&k_refs, 1)?, Tensor::cat(&v_refs, 1)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn average_pool_1d_averages_clamped_windows() {
        let scores = [1.0, 3.0, 5.0, 7.0];
        assert_eq!(average_pool_1d(&scores, 1), scores.to_vec());
        assert_eq!(average_pool_1d(&scores, 3), vec![2.0, 3.0, 5.0, 6.0]);
    }

    #[test]
    fn select_layer_indices_keeps_sinks_tail_and_top_scores() {
        // prefix_len = 10, total_len = 12, obs tail = [10, 12).
        // Two KV heads with different peaks: head 0 peaks at 4, head 1 peaks at 4 and 7.
        let mut scores = vec![0.0f32; 2 * 10];
        scores[2] = 0.2;
        scores[4] = 0.9;
        scores[10 + 4] = 0.5;
        scores[10 + 7] = 0.8;
        let params = PhaseSelectParams {
            budget: 6,
            obs_window: 2,
            sinks: 1,
            pool_kernel: 1,
        };
        let got = select_layer_indices(&scores, 2, 10, 12, &params).expect("select indices");
        assert_eq!(got, vec![0, 2, 4, 7, 10, 11]);
    }

    #[test]
    fn select_layer_indices_budget_smaller_than_mandatory_keeps_mandatory() {
        let scores = vec![1.0f32; 2 * 20];
        let params = PhaseSelectParams {
            budget: 2,
            obs_window: 5,
            sinks: 4,
            pool_kernel: 3,
        };
        let got = select_layer_indices(&scores, 2, 20, 25, &params).expect("select indices");
        assert_eq!(got, vec![0, 1, 2, 3, 20, 21, 22, 23, 24]);
    }

    #[test]
    fn select_layer_indices_ties_are_deterministic() {
        let scores = vec![1.0f32; 12]; // 1 kv head, prefix 12, 4 trailing positions.
        let params = PhaseSelectParams {
            budget: 6,
            obs_window: 4,
            sinks: 1,
            pool_kernel: 1,
        };
        let a = select_layer_indices(&scores, 1, 12, 16, &params).expect("select a");
        let b = select_layer_indices(&scores, 1, 12, 16, &params).expect("select b");
        assert_eq!(a, b);
        assert_eq!(a, vec![0, 1, 12, 13, 14, 15]);
    }

    #[test]
    fn select_sparse_kv_selects_aligned_pages_and_recent_tail_per_group() {
        let dev = Device::Cpu;
        let (n_kv, s, d) = (2, 40, 4);
        let mut k_data = vec![0.0f32; n_kv * s * d];
        // Group 0 spike in page 5 (positions 20..24), group 1 spike in page 2 (positions 8..12).
        for pos in 20..24 {
            k_data[pos * d] = 100.0;
        }
        for pos in 8..12 {
            k_data[(s + pos) * d] = 100.0;
        }
        // Fill remaining values with small positive baseline to verify max bounds stay below 100.
        for val in &mut k_data {
            if *val == 0.0 {
                *val = 0.25;
            }
        }
        let k = Tensor::from_vec(k_data, (1, n_kv, s, d), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let v = Tensor::from_vec(vec![1.0f32; n_kv * s * d], (1, n_kv, s, d), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let q = Tensor::from_vec(
            vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            (1, 2, 1, d),
            &dev,
        )
        .unwrap();

        let cfg = SparseDecodeConfig {
            top_k: 4,
            recent_tail: 2,
            page_size: 4,
            head_dim_top_k: 1,
        };
        let (k_sel, v_sel) = select_sparse_kv(&q, &k, &v, &cfg).expect("sparse gather");
        assert_eq!(k_sel.dims4().unwrap(), (1, 2, 6, 4));
        assert_eq!(k_sel.dtype(), DType::F16);
        assert_eq!(v_sel.dtype(), DType::F16);

        let k_flat = k_sel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Head 0 should contain positions 20..24 (dim 0 = 100) then 38, 39 (dim 0 = 0.25).
        let head0_dim0: Vec<f32> = (0..6).map(|t| k_flat[t * 4]).collect();
        let head1_dim0: Vec<f32> = (0..6).map(|t| k_flat[(6 + t) * 4]).collect();
        assert_eq!(head0_dim0, vec![100.0, 100.0, 100.0, 100.0, 0.25, 0.25]);
        assert_eq!(head1_dim0, vec![100.0, 100.0, 100.0, 100.0, 0.25, 0.25]);
    }

    #[test]
    fn observation_score_accumulation_sums_over_queries_and_gqa_groups() {
        let dev = Device::Cpu;
        // 4 query heads (2 kv heads x 2 groups), 8 query rows, 8 keys; uniform softmax 1/8.
        let probs = Tensor::from_vec(vec![0.125f32; 4 * 8 * 8], (1, 4, 8, 8), &dev).unwrap();
        let mut stored = None;
        accumulate_observation_scores(&mut stored, &probs, 0, 3, 2, 2).unwrap();
        // offset != 0 and window == 0 do nothing.
        accumulate_observation_scores(&mut stored, &probs, 8, 3, 2, 2).unwrap();
        let flat = drain_layer_scores(&mut stored).unwrap().unwrap();
        assert!(drain_layer_scores(&mut stored).unwrap().is_none());
        assert_eq!(flat.len(), 2 * 5);
        // 3 observation queries x 2 group heads x 1/8 probability = 0.75 per position.
        for v in flat {
            assert!((v - 0.75).abs() < 1e-5, "unexpected score {v}");
        }
    }

    #[test]
    fn select_sparse_kv_falls_back_to_newest_token_when_budgets_are_zero() {
        let dev = Device::Cpu;
        let k = Tensor::ones((1, 1, 8, 2), DType::F32, &dev).unwrap();
        let v = k.clone();
        let q = Tensor::ones((1, 1, 1, 2), DType::F32, &dev).unwrap();
        let cfg = SparseDecodeConfig {
            top_k: 0,
            recent_tail: 0,
            page_size: 4,
            head_dim_top_k: 1,
        };
        let (ks, _vs) = select_sparse_kv(&q, &k, &v, &cfg).expect("fallback gather");
        assert_eq!(ks.dims4().unwrap(), (1, 1, 1, 2));
    }
}
