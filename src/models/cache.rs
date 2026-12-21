use candle_core::{DType, Device, Result, Tensor};

/// Layout of one KV-cache tensor (keys or values) for a single model.
///
/// The NVIDIA cross-model paper's "matched KV" condition is:
/// `source.num_kv_heads == target.num_kv_heads` and
/// `source.head_dim == target.head_dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CacheLayout {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl CacheLayout {
    /// Returns true when two layouts have the same KV-head count and per-head
    /// dimension, which is the matched-KV precondition for closed-form mappers.
    pub fn kv_is_matched(&self, other: &Self) -> bool {
        self.num_kv_heads == other.num_kv_heads && self.head_dim == other.head_dim
    }
}

/// A strongly-typed wrapper around per-layer key/value tensors.
///
/// Internal shape convention is `(batch, num_kv_heads, seq_len, head_dim)`.
#[derive(Debug, Clone)]
pub struct Cache {
    pub layout: CacheLayout,
    pub layers: Vec<(Tensor, Tensor)>,
}

impl Cache {
    /// Construct from raw layers, validating that every layer matches the
    /// declared layout.
    pub fn new(layout: CacheLayout, layers: Vec<(Tensor, Tensor)>) -> Result<Self> {
        for (i, (k, v)) in layers.iter().enumerate() {
            Self::check_tensor("K", i, k, &layout)?;
            Self::check_tensor("V", i, v, &layout)?;
        }
        Ok(Self { layout, layers })
    }

    fn check_tensor(name: &str, layer: usize, tensor: &Tensor, layout: &CacheLayout) -> Result<()> {
        let shape = tensor.dims4()?;
        if tensor.dtype() != layout.dtype {
            candle_core::bail!(
                "cache layer {layer} {name} dtype mismatch: expected {:?}, got {:?}",
                layout.dtype,
                tensor.dtype()
            );
        }
        if shape.1 != layout.num_kv_heads || shape.3 != layout.head_dim {
            candle_core::bail!(
                "cache layer {layer} {name} shape mismatch: expected (B, {}, T, {}), got {:?}",
                layout.num_kv_heads,
                layout.head_dim,
                shape
            );
        }
        Ok(())
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn device(&self) -> Device {
        self.layers
            .first()
            .map(|(k, _)| k.device().clone())
            .unwrap_or(Device::Cpu)
    }

    /// Extract a single head from a single layer. Shape is
    /// `(batch, 1, seq_len, head_dim)`.
    pub fn head(&self, layer: usize, head: usize, kv: KV) -> Result<Tensor> {
        let (k, v) = &self.layers[layer];
        let tensor = match kv {
            KV::K => k,
            KV::V => v,
        };
        if head >= self.layout.num_kv_heads {
            candle_core::bail!(
                "head index {head} out of bounds for {} KV heads",
                self.layout.num_kv_heads
            );
        }
        tensor.narrow(1, head, 1)
    }

    /// Replace a single head of a single layer.
    pub fn set_head(&mut self, layer: usize, head: usize, kv: KV, value: Tensor) -> Result<()> {
        let (k, v) = &mut self.layers[layer];
        let tensor = match kv {
            KV::K => k,
            KV::V => v,
        };
        if head >= self.layout.num_kv_heads {
            candle_core::bail!(
                "head index {head} out of bounds for {} KV heads",
                self.layout.num_kv_heads
            );
        }
        let left = if head == 0 {
            None
        } else {
            Some(tensor.narrow(1, 0, head)?)
        };
        let right = if head + 1 == self.layout.num_kv_heads {
            None
        } else {
            Some(tensor.narrow(1, head + 1, self.layout.num_kv_heads - head - 1)?)
        };
        let mut parts: Vec<&Tensor> = Vec::with_capacity(3);
        if let Some(ref l) = left {
            parts.push(l);
        }
        parts.push(&value);
        if let Some(ref r) = right {
            parts.push(r);
        }
        *tensor = Tensor::cat(&parts, 1)?;
        Ok(())
    }

    /// Flatten all heads of a single layer into one tensor. Shape becomes
    /// `(batch, 1, seq_len, num_kv_heads * head_dim)`.
    pub fn layer_flat(&self, layer: usize, kv: KV) -> Result<Tensor> {
        let (k, v) = &self.layers[layer];
        let tensor = match kv {
            KV::K => k,
            KV::V => v,
        };
        let (b, n_kv, t, d) = tensor.dims4()?;
        tensor.reshape((b, 1, t, n_kv * d))
    }
}

/// Marker for key vs value tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KV {
    K,
    V,
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::*;

    fn dummy_tensor(
        device: &Device,
        shape: (usize, usize, usize, usize),
    ) -> candle_core::Result<Tensor> {
        let (b, h, t, d) = shape;
        let data: Vec<f32> = (0..(b * h * t * d)).map(|i| i as f32).collect();
        Tensor::from_vec(data, (b, h, t, d), device)
    }

    #[test]
    fn cache_new_validates_layout() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F32,
        };
        let layers = vec![
            (
                dummy_tensor(&device, (1, 4, 3, 8)).unwrap(),
                dummy_tensor(&device, (1, 4, 3, 8)).unwrap(),
            ),
            (
                dummy_tensor(&device, (1, 4, 5, 8)).unwrap(),
                dummy_tensor(&device, (1, 4, 5, 8)).unwrap(),
            ),
        ];
        let cache = Cache::new(layout, layers).unwrap();
        assert_eq!(cache.num_layers(), 2);
        assert_eq!(cache.layout, layout);
    }

    #[test]
    fn cache_layout_kv_matched() {
        let a = CacheLayout {
            num_layers: 16,
            num_kv_heads: 8,
            head_dim: 128,
            dtype: DType::BF16,
        };
        let b = CacheLayout {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
            dtype: DType::F32,
        };
        assert!(a.kv_is_matched(&b));
        let c = CacheLayout {
            num_layers: 32,
            num_kv_heads: 4,
            head_dim: 128,
            dtype: DType::F32,
        };
        assert!(!a.kv_is_matched(&c));
    }

    #[test]
    fn cache_head_accessor() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F32,
        };
        let layers = vec![(
            dummy_tensor(&device, (1, 4, 3, 8)).unwrap(),
            dummy_tensor(&device, (1, 4, 3, 8)).unwrap(),
        )];
        let cache = Cache::new(layout, layers).unwrap();
        let head = cache.head(0, 2, KV::K).unwrap();
        assert_eq!(head.dims4().unwrap(), (1, 1, 3, 8));
    }

    #[test]
    fn cache_layer_flat_shape() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F32,
        };
        let layers = vec![(
            dummy_tensor(&device, (2, 4, 5, 8)).unwrap(),
            dummy_tensor(&device, (2, 4, 5, 8)).unwrap(),
        )];
        let cache = Cache::new(layout, layers).unwrap();
        let flat = cache.layer_flat(0, KV::K).unwrap();
        assert_eq!(flat.dims4().unwrap(), (2, 1, 5, 32));
    }

    #[test]
    fn cache_set_head_roundtrip() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 3,
            head_dim: 2,
            dtype: DType::F32,
        };
        let k = dummy_tensor(&device, (1, 3, 2, 2)).unwrap();
        let v = dummy_tensor(&device, (1, 3, 2, 2)).unwrap();
        let mut cache = Cache::new(layout, vec![(k.clone(), v.clone())]).unwrap();
        let replacement = Tensor::zeros((1, 1, 2, 2), DType::F32, &device).unwrap();
        cache.set_head(0, 1, KV::K, replacement).unwrap();
        let head = cache.head(0, 1, KV::K).unwrap();
        assert_eq!(head.dims4().unwrap(), (1, 1, 2, 2));
    }
}
