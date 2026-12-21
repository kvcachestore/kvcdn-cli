use anyhow::{Context, Result};
use candle_core::{DType, Tensor};

use crate::models::KVCache;

/// Per-tensor symmetric int8 quantization.
///
/// Matches kvstore's `quantize_int8`: `scale = max(|t|) / 127` over the whole
/// tensor, and values are rounded to `[-127, 127]`. Candle 0.10 does not
/// expose `DType::I8`, so the signed values are stored in `U8` with a +128
/// offset; the dequantizer recenters before scaling.
pub fn quantize_tensor(t: &Tensor) -> Result<(Tensor, Tensor)> {
    let (scale, q, _) = quantize_tensor_with_offset(t, None)?;
    Ok((scale, q))
}

/// Quantize a tensor after removing a shared per-tensor offset (PRO-KV).
///
/// When `offset` is `Some`, the offset is subtracted before scaling, so a
/// tensor whose values cluster away from zero spends its whole quantization
/// range on the actual spread instead of re-storing the same mean. The offset
/// is stored alongside the scale and added back exactly during dequantization;
/// `None` reproduces the plain symmetric path byte-for-byte.
pub fn quantize_tensor_with_offset(
    t: &Tensor,
    offset: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let f32_t = t.to_dtype(DType::F32)?;
    let centered = match offset {
        Some(off) => f32_t.broadcast_sub(off)?,
        None => f32_t,
    };
    let abs = centered.abs()?;
    let max = abs.max_all()?;
    let scale = max.clamp(1e-12f64, f64::MAX)?;

    let normalized = (centered.broadcast_div(&scale)? * 127.0f64)?;
    let q = (normalized.round()?.clamp(-127.0f64, 127.0f64)? + 128.0f64)?;
    let q = q
        .to_dtype(DType::U8)
        .context("converting quantized values to U8")?;

    Ok((scale, q, offset.cloned()))
}

/// Dequantize a U8-stored symmetric int8 tensor back to the target dtype.
pub fn dequantize_tensor(scale: &Tensor, q: &Tensor, target_dtype: DType) -> Result<Tensor> {
    dequantize_tensor_with_offset(scale, q, target_dtype, None)
}

/// Dequantize with the offset subtracted during quantization (PRO-KV).
pub fn dequantize_tensor_with_offset(
    scale: &Tensor,
    q: &Tensor,
    target_dtype: DType,
    offset: Option<&Tensor>,
) -> Result<Tensor> {
    let centered = (q.to_dtype(DType::F32)? - 128.0f64)?;
    let x = (centered.broadcast_mul(scale)? / 127.0f64)?;
    let x = match offset {
        Some(off) => x.broadcast_add(off)?,
        None => x,
    };
    x.to_dtype(target_dtype)
        .with_context(|| format!("dequantizing to {target_dtype:?}"))
}

/// Quantize an entire KV cache, returning per-layer
/// `(k_scale, k_quant, v_scale, v_quant)`.
pub fn quantize_kv(cache: &KVCache) -> Result<QuantizedLayers> {
    cache
        .iter()
        .enumerate()
        .map(|(i, (k, v))| {
            let (k_s, k_q, _) = quantize_tensor_with_offset(k, None)
                .with_context(|| format!("quantizing key tensor for layer {i}"))?;
            let (v_s, v_q, _) = quantize_tensor_with_offset(v, None)
                .with_context(|| format!("quantizing value tensor for layer {i}"))?;
            Ok((k_s, k_q, v_s, v_q))
        })
        .collect()
}

/// Per-layer mean offsets (key, value) used by PRO-KV for one cache.
pub type Offsets = Vec<(Tensor, Tensor)>;
/// Quantized layers: per-layer (k_scale, k_quant, v_scale, v_quant).
pub type QuantizedLayers = Vec<(Tensor, Tensor, Tensor, Tensor)>;

/// Reduce a tensor to a single-element F32 tensor holding its mean, so the
/// PRO-KV offset costs 4 bytes on disk instead of a full-size tensor.
fn scalar_offset(t: &Tensor) -> Result<Tensor> {
    let mean = t.to_dtype(DType::F32)?.mean_all()?;
    let value = mean.flatten_all()?.to_vec1::<f32>()?[0];
    Tensor::new(&[value], t.device()).context("building scalar offset tensor")
}

/// Quantize a KV cache with a per-layer mean offset (PRO-KV).
///
/// Returns the quantized layers in the same shape as [`quantize_kv`] plus the
/// per-layer offsets needed to dequantize. Offsets are computed from the cache
/// itself, so the same offsets can be recovered by any consumer that stores
/// them; see [`dequantize_kv_pro`] for the matching decode path.
pub fn quantize_kv_pro(cache: &KVCache) -> Result<(QuantizedLayers, Offsets)> {
    let mut layers = Vec::with_capacity(cache.len());
    let mut offsets = Vec::with_capacity(cache.len());
    for (i, (k, v)) in cache.iter().enumerate() {
        // Reduce the per-tensor mean to a single-element tensor so the offset
        // costs 4 bytes on disk instead of a full-size tensor. broadcast_sub/add
        // handle the [1] shape transparently.
        let k_mean = scalar_offset(k)?;
        let v_mean = scalar_offset(v)?;
        let (k_s, k_q, k_off) = quantize_tensor_with_offset(k, Some(&k_mean))
            .with_context(|| format!("quantizing key tensor for layer {i}"))?;
        let (v_s, v_q, v_off) = quantize_tensor_with_offset(v, Some(&v_mean))
            .with_context(|| format!("quantizing value tensor for layer {i}"))?;
        layers.push((k_s, k_q, v_s, v_q));
        offsets.push((
            k_off.context("key offset must be present when quantizing with PRO-KV")?,
            v_off.context("value offset must be present when quantizing with PRO-KV")?,
        ));
    }
    Ok((layers, offsets))
}

/// Dequantize PRO-KV layers back into a KV cache, adding the stored offsets
/// back exactly as they were subtracted.
pub fn dequantize_kv_pro(
    layers: &QuantizedLayers,
    offsets: &Offsets,
    target_dtype: DType,
) -> Result<KVCache> {
    if layers.len() != offsets.len() {
        anyhow::bail!(
            "layer/offset count mismatch: {} layers vs {} offsets",
            layers.len(),
            offsets.len()
        );
    }
    layers
        .iter()
        .zip(offsets.iter())
        .enumerate()
        .map(|(i, ((k_s, k_q, v_s, v_q), (k_off, v_off)))| {
            let k = dequantize_tensor_with_offset(k_s, k_q, target_dtype, Some(k_off))
                .with_context(|| format!("dequantizing key tensor for layer {i}"))?;
            let v = dequantize_tensor_with_offset(v_s, v_q, target_dtype, Some(v_off))
                .with_context(|| format!("dequantizing value tensor for layer {i}"))?;
            Ok((k, v))
        })
        .collect()
}

/// Compute the maximum absolute dequantization error for a cache.
pub fn max_quant_error(cache: &KVCache, target_dtype: DType) -> Result<f32> {
    let mut max_err: f32 = 0.0;
    for (k, v) in cache {
        let (k_s, k_q, _) = quantize_tensor_with_offset(k, None)?;
        let k_dq = dequantize_tensor_with_offset(&k_s, &k_q, target_dtype, None)?;
        let err = (k.to_dtype(DType::F32)? - k_dq.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        max_err = max_err.max(err);

        let (v_s, v_q, _) = quantize_tensor_with_offset(v, None)?;
        let v_dq = dequantize_tensor_with_offset(&v_s, &v_q, target_dtype, None)?;
        let err = (v.to_dtype(DType::F32)? - v_dq.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        max_err = max_err.max(err);
    }
    Ok(max_err)
}

/// Compute the maximum absolute dequantization error for a PRO-KV cache:
/// quantize with per-layer mean offsets, then measure against the original.
pub fn max_quant_error_pro(cache: &KVCache, target_dtype: DType) -> Result<f32> {
    let (layers, offsets) = quantize_kv_pro(cache)?;
    let dq = dequantize_kv_pro(&layers, &offsets, target_dtype)?;
    let mut max_err: f32 = 0.0;
    for (orig, deq) in cache.iter().zip(dq.iter()) {
        for (a, b) in [
            (orig.0.clone(), deq.0.clone()),
            (orig.1.clone(), deq.1.clone()),
        ] {
            let err = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            max_err = max_err.max(err);
        }
    }
    Ok(max_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    fn round_trip_quantization() -> Result<()> {
        let dev = Device::Cpu;
        let len: usize = 8 * 32 * 128;
        let deterministic_values = Tensor::arange(0u32, len as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape((1, 8, 32, 128))?;
        let t =
            (deterministic_values.broadcast_div(&Tensor::new((len / 2) as f32, &dev)?)? - 1.0f64)?;
        let (scale, q) = quantize_tensor(&t)?;
        let dq = dequantize_tensor(&scale, &q, DType::F32)?;
        let err = (t - dq)?.abs()?.max_all()?.to_scalar::<f32>()?;
        println!("max err {err}");
        assert!(err < 0.02);
        Ok(())
    }

    #[test]
    fn round_trip_quantization_fp8() -> Result<()> {
        let dev = Device::Cpu;
        let len: usize = 8 * 32 * 128;
        let deterministic_values = Tensor::arange(0u32, len as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape((1, 8, 32, 128))?;
        let t =
            (deterministic_values.broadcast_div(&Tensor::new((len / 2) as f32, &dev)?)? - 1.0f64)?;
        let (scale, q) = quantize_tensor(&t)?;
        let dq = dequantize_tensor(&scale, &q, DType::F8E4M3)?;
        let err = (t.to_dtype(DType::F32)? - dq.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        println!("max err {err}");
        assert!(err < 0.5);
        Ok(())
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use candle_core::{Device, Tensor};
    use proptest::prelude::*;
    use proptest::test_runner::TestCaseError;

    /// Generate an arbitrary rank-4 tensor with small, finite f32 values.
    ///
    /// The ranges are intentionally small so each case is fast, while still
    /// exercising many batch/head/token/head-dim combinations.
    fn arb_rank4_tensor() -> impl Strategy<Value = Tensor> {
        (1usize..=2, 1usize..=4, 1usize..=64, 8usize..=64).prop_flat_map(
            |(batch, heads, tokens, head_dim)| {
                let len = batch * heads * tokens * head_dim;
                prop::collection::vec(-10.0f32..=10.0f32, len).prop_map(move |values| {
                    Tensor::from_vec(values, (batch, heads, tokens, head_dim), &Device::Cpu)
                        .expect("valid tensor")
                })
            },
        )
    }

    fn prop_ok<T, E: std::fmt::Display>(
        result: std::result::Result<T, E>,
    ) -> std::result::Result<T, TestCaseError> {
        result.map_err(|e| TestCaseError::fail(e.to_string()))
    }

    proptest! {
        // Keep CI fast: 64 cases is enough to sample the shape/value space.
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

        #[test]
        fn roundtrip_error_bounded(t in arb_rank4_tensor()) {
            let (scale, q) = prop_ok(quantize_tensor(&t))?;
            let dq = prop_ok(dequantize_tensor(&scale, &q, DType::F32))?;
            let scale_scalar = prop_ok(scale.to_scalar::<f32>())?;
            let max_err = prop_ok((t.clone() - dq)?.abs()?.max_all()?.to_scalar::<f32>())?;
            prop_assert!(
                max_err <= 0.5 * scale_scalar,
                "max_err {max_err} exceeds 0.5*scale {scale_scalar}"
            );
            prop_assert!(q.shape() == t.shape());
            prop_assert_eq!(q.rank(), 4);
        }

        #[test]
        fn zero_preservation(t in arb_rank4_tensor()) {
            let zeros = prop_ok(Tensor::zeros(t.shape().dims(), DType::F32, t.device()))?;
            let (scale, q) = prop_ok(quantize_tensor(&zeros))?;
            let dq = prop_ok(dequantize_tensor(&scale, &q, DType::F32))?;
            let max_abs = prop_ok(dq.abs()?.max_all()?.to_scalar::<f32>())?;
            prop_assert_eq!(max_abs, 0.0, "dequantized zeros should remain zero (scale={})", prop_ok(scale.to_scalar::<f32>())?);
        }

        #[test]
        fn scale_positivity_and_shape(t in arb_rank4_tensor()) {
            let (scale, q) = prop_ok(quantize_tensor(&t))?;
            let scale_scalar = prop_ok(scale.to_scalar::<f32>())?;
            prop_assert!(scale_scalar.is_finite());
            prop_assert!(scale_scalar > 0.0, "scale must be positive, got {scale_scalar}");
            prop_assert!(q.shape() == t.shape());
            prop_assert_eq!(q.rank(), 4);
        }

        #[test]
        fn determinism(t in arb_rank4_tensor()) {
            let (scale1, q1) = prop_ok(quantize_tensor(&t))?;
            let (scale2, q2) = prop_ok(quantize_tensor(&t))?;
            let scale_diff = prop_ok((scale1 - scale2)?.abs()?.max_all()?.to_scalar::<f32>())?;
            let q_diff = prop_ok((q1.to_dtype(DType::F32)? - q2.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>())?;
            prop_assert_eq!(scale_diff, 0.0, "scale should be deterministic");
            prop_assert_eq!(q_diff, 0.0, "quantized tensor should be deterministic");
        }
    }

    #[test]
    fn all_zeros_scale_clamped() -> Result<()> {
        let dev = Device::Cpu;
        let t = Tensor::zeros((1, 1, 1, 8), DType::F32, &dev)?;
        let (scale, q) = quantize_tensor(&t)?;
        let scale_scalar = scale.to_scalar::<f32>()?;
        assert!(
            (scale_scalar - 1e-12).abs() < 1e-18,
            "expected clamped scale 1e-12, got {scale_scalar}"
        );
        let dq = dequantize_tensor(&scale, &q, DType::F32)?;
        let max_abs = dq.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(max_abs, 0.0);
        Ok(())
    }

    #[test]
    fn single_element_tensor() -> Result<()> {
        let dev = Device::Cpu;
        let t = Tensor::new(&[[[[1.0f32]]]], &dev)?;
        let (scale, q) = quantize_tensor(&t)?;
        let dq = dequantize_tensor(&scale, &q, DType::F32)?;
        let err = (t - dq)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err.is_finite());
        assert!(err < 0.02, "single-element error {err} too large");
        Ok(())
    }

    #[test]
    fn large_tensor_quantization() -> Result<()> {
        let dev = Device::Cpu;
        let shape = (1, 8, 256, 64);
        let len: usize = shape.0 * shape.1 * shape.2 * shape.3;
        let deterministic_values = Tensor::arange(0u32, len as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape(shape)?;
        let t =
            (deterministic_values.broadcast_div(&Tensor::new((len / 2) as f32, &dev)?)? - 1.0f64)?;
        let (scale, q) = quantize_tensor(&t)?;
        let dq = dequantize_tensor(&scale, &q, DType::F32)?;
        let err = (t - dq)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err < 0.02, "large tensor error {err} too large");
        Ok(())
    }

    #[test]
    fn max_quant_error_for_bf16_and_fp8() -> Result<()> {
        let dev = Device::Cpu;
        let len: usize = 2 * 4 * 8;
        let cache: KVCache = (0..2)
            .map(|layer| {
                let base = (layer * len) as u32;
                let values = Tensor::arange(base, base + len as u32, &dev)?
                    .to_dtype(DType::F32)?
                    .reshape((1, 2, 4, 8))?;
                let t = (values.broadcast_div(&Tensor::new((len / 2) as f32, &dev)?)? - 1.0f64)?;
                let k = t.clone();
                let v = t;
                Ok((k, v))
            })
            .collect::<Result<Vec<_>>>()?;
        let err_bf16 = max_quant_error(&cache, DType::BF16)?;
        assert!(err_bf16.is_finite(), "BF16 error must be finite");
        let err_fp8 = max_quant_error(&cache, DType::F8E4M3)?;
        assert!(err_fp8.is_finite(), "FP8 error must be finite");
        Ok(())
    }

    /// A cache whose values cluster far from zero: plain symmetric int8 must
    /// spend nearly its whole range re-storing the shared offset, while PRO-KV
    /// centers on it and quantizes only the spread.
    fn offset_heavy_cache(dev: &Device) -> Result<KVCache> {
        let len: usize = 4 * 8 * 16;
        let values = Tensor::arange(0u32, len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((1, 4, 8, 16))?;
        // Spread of ~2 with a ~32 offset: plain symmetric quantization wastes
        // ~97% of its range re-storing the offset.
        let k = ((values.broadcast_div(&Tensor::new(32.0f32, dev)?)? - 0.5f64)? + 32.0f64)?;
        let v = k.clone();
        Ok(vec![(k, v)])
    }

    #[test]
    fn pro_kv_reduces_max_error_on_offset_heavy_cache() -> Result<()> {
        let dev = Device::Cpu;
        let cache = offset_heavy_cache(&dev)?;
        let plain = max_quant_error(&cache, DType::F32)?;
        let pro = max_quant_error_pro(&cache, DType::F32)?;
        assert!(
            pro < plain,
            "PRO-KV error {pro} should beat plain symmetric error {plain}"
        );
        // The cache has a ~16 spread around a ~32 offset over 254 levels.
        // Plain symmetric error is ~half the full range (~0.18); mean-centering
        // drops it to ~half the spread (~0.03), a ~6x reduction. Assert the
        // real bound rather than an idealized one.
        assert!(
            pro < 0.05 && plain > 4.0 * pro,
            "expected plain {plain} >> pro {pro}"
        );
        Ok(())
    }

    #[test]
    fn pro_kv_roundtrip_preserves_zero_mean_centering() -> Result<()> {
        let dev = Device::Cpu;
        let cache = offset_heavy_cache(&dev)?;
        let (layers, offsets) = quantize_kv_pro(&cache)?;
        let dq = dequantize_kv_pro(&layers, &offsets, DType::F32)?;
        // Offsets must equal the per-layer means that were subtracted (stored
        // as single-element tensors).
        fn first_f32(t: &Tensor) -> Result<f32> {
            Ok(t.flatten_all()?.to_vec1::<f32>()?[0])
        }
        for (orig, (k_off, v_off)) in cache.iter().zip(offsets.iter()) {
            let k_mean = first_f32(&orig.0.to_dtype(DType::F32)?.mean_all()?)?;
            let v_mean = first_f32(&orig.1.to_dtype(DType::F32)?.mean_all()?)?;
            let k_got = first_f32(k_off)?;
            let v_got = first_f32(v_off)?;
            assert!(
                (k_got - k_mean).abs() < 1e-4,
                "key offset {k_got} must equal the layer mean {k_mean}"
            );
            assert!(
                (v_got - v_mean).abs() < 1e-4,
                "value offset {v_got} must equal the layer mean {v_mean}"
            );
        }
        assert_eq!(dq.len(), cache.len());
        Ok(())
    }

    #[test]
    fn pro_kv_layer_count_mismatch_is_rejected() -> Result<()> {
        let dev = Device::Cpu;
        let cache = offset_heavy_cache(&dev)?;
        let (layers, _offsets) = quantize_kv_pro(&cache)?;
        let empty: Offsets = Vec::new();
        let err = dequantize_kv_pro(&layers, &empty, DType::F32).expect_err("mismatch must error");
        assert!(
            err.to_string().contains("mismatch"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
