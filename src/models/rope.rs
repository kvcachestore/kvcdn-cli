use std::f32::consts::PI;

use candle_core::{DType, Device, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
#[non_exhaustive]
pub struct RopeScaling {
    pub factor: f32,
    #[serde(default = "default_low_freq_factor")]
    pub low_freq_factor: f32,
    #[serde(default = "default_high_freq_factor")]
    pub high_freq_factor: f32,
    pub original_max_position_embeddings: usize,
}

fn default_low_freq_factor() -> f32 {
    1.0
}

fn default_high_freq_factor() -> f32 {
    4.0
}

/// Minimal rope configuration needed to strip or re-apply position encoding
/// independently of any particular model implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RopeConfig {
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeScaling>,
}

/// Position encoding that can be inverted.
///
/// Cross-model mappers fit on position-free keys, so they need to strip source
/// RoPE and re-apply target RoPE. Since RoPE is a block-diagonal rotation,
/// `strip` is `apply` with negated sin.
pub trait Rope {
    /// Apply position-dependent rotation to queries and keys at `offset`.
    ///
    /// `x` shape is `(batch, num_heads, seq_len, head_dim)`.
    fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor>;

    /// Remove position-dependent rotation from keys at `offset`.
    ///
    /// This is the inverse of `apply` so that
    /// `apply(strip(x, offset), offset) == x` for RoPE.
    fn strip(&self, x: &Tensor, offset: usize) -> Result<Tensor>;
}

/// Precomputed sin/cos tables for standard rotary embeddings.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    pub fn new(
        head_dim: usize,
        max_position_embeddings: usize,
        rope_theta: f32,
        rope_scaling: Option<&RopeScaling>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f32 / head_dim as f32))
            .collect();

        let inv_freq = match rope_scaling {
            None => inv_freq,
            Some(rope_scaling) => {
                let low_freq_wavelen = rope_scaling.original_max_position_embeddings as f32
                    / rope_scaling.low_freq_factor;
                let high_freq_wavelen = rope_scaling.original_max_position_embeddings as f32
                    / rope_scaling.high_freq_factor;
                inv_freq
                    .into_iter()
                    .map(|freq| {
                        let wavelen = 2. * PI / freq;
                        if wavelen < high_freq_wavelen {
                            freq
                        } else if wavelen > low_freq_wavelen {
                            freq / rope_scaling.factor
                        } else {
                            let smooth = (rope_scaling.original_max_position_embeddings as f32
                                / wavelen
                                - rope_scaling.low_freq_factor)
                                / (rope_scaling.high_freq_factor - rope_scaling.low_freq_factor);
                            (1. - smooth) * freq / rope_scaling.factor + smooth * freq
                        }
                    })
                    .collect()
            }
        };

        let theta = Tensor::new(inv_freq, device)?;
        let idx_theta = Tensor::arange(0, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?
            .matmul(&theta.reshape((1, theta.elem_count()))?)?;
        Ok(Self {
            cos: idx_theta.cos()?.to_dtype(dtype)?,
            sin: idx_theta.sin()?.to_dtype(dtype)?,
        })
    }

    pub fn from_config(
        cfg: &RopeConfig,
        max_position_embeddings: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::new(
            cfg.head_dim,
            max_position_embeddings,
            cfg.rope_theta,
            cfg.rope_scaling.as_ref(),
            dtype,
            device,
        )
    }
}

impl Rope for RotaryEmbedding {
    fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let seq_len = x.dim(2)?;
        let cos = self.cos.narrow(0, offset, seq_len)?;
        let sin = self.sin.narrow(0, offset, seq_len)?;
        candle_nn::rotary_emb::rope(x, &cos, &sin)
    }

    fn strip(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        // RoPE is its own inverse when sin is negated.
        let seq_len = x.dim(2)?;
        let cos = self.cos.narrow(0, offset, seq_len)?;
        let sin = self.sin.narrow(0, offset, seq_len)?.neg()?;
        candle_nn::rotary_emb::rope(x, &cos, &sin)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NoOpRope;

impl Rope for NoOpRope {
    fn apply(&self, _x: &Tensor, _offset: usize) -> Result<Tensor> {
        candle_core::bail!("this model family does not expose RoPE operations")
    }

    fn strip(&self, _x: &Tensor, _offset: usize) -> Result<Tensor> {
        candle_core::bail!("this model family does not expose RoPE operations")
    }
}

/// Build a concrete `RotaryEmbedding` from a `RopeConfig`, or `NoOpRope` if the
/// caller passes `None`.
pub fn rope_from_config(
    cfg: Option<&RopeConfig>,
    max_position_embeddings: usize,
    dtype: DType,
    device: &Device,
) -> Result<Box<dyn Rope + Send + Sync>> {
    match cfg {
        Some(c) => Ok(Box::new(RotaryEmbedding::from_config(
            c,
            max_position_embeddings,
            dtype,
            device,
        )?)),
        None => Ok(Box::new(NoOpRope)),
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;

    #[test]
    fn rotary_apply_strip_roundtrip() {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(8, 32, 10_000.0, None, DType::F32, &device).unwrap();
        let x = Tensor::randn(0f32, 1f32, (1, 2, 4, 8), &device).unwrap();
        let stripped = rope.strip(&x, 0).unwrap();
        let restored = rope.apply(&stripped, 0).unwrap();
        // Allow small numerical drift from the trig round-trip.
        let diff = (x - restored)
            .unwrap()
            .abs()
            .unwrap()
            .mean_all()
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert!(diff < 1e-4, "roundtrip diff too large: {diff}");
    }

    #[test]
    fn rope_scaling_preserves_default_dims() {
        let device = Device::Cpu;
        let scaling = RopeScaling {
            factor: 4.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        };
        let rope =
            RotaryEmbedding::new(8, 32, 10_000.0, Some(&scaling), DType::F32, &device).unwrap();
        let x = Tensor::randn(0f32, 1f32, (1, 2, 4, 8), &device).unwrap();
        let y = rope.apply(&x, 0).unwrap();
        assert_eq!(x.dims4().unwrap(), y.dims4().unwrap());
    }
}
