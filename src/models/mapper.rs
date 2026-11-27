use candle_core::{DType, Result, Tensor};

use crate::models::cache::{Cache, CacheLayout};
use crate::models::rope::{Rope, RopeConfig, RotaryEmbedding};

/// Abstraction over a cross-model KV-cache mapper.
///
/// Implementations include identity, per-head ridge regression, MLP, or any
/// future mapping function described in the cross-model KV literature.
pub trait KVMapper {
    /// Identifier of the source model family this mapper accepts.
    fn source_model_id(&self) -> &str;

    /// Identifier of the target model family this mapper produces.
    fn target_model_id(&self) -> &str;

    /// Cache layout expected from the source model.
    fn source_layout(&self) -> CacheLayout;

    /// Cache layout produced for the target model.
    fn target_layout(&self) -> CacheLayout;

    /// Return the source and target rope configurations, if available.
    ///
    /// A mapper that supports RoPE factoring needs both configs to strip source
    /// RoPE and re-apply target RoPE.
    fn rope_configs(&self) -> Option<(RopeConfig, RopeConfig)>;

    /// Map a source cache into the target format.
    ///
    /// `positions` is a 1-D tensor of absolute token positions for the cache
    /// tokens (length = source seq_len). Implementations that do not need
    /// positions may ignore it.
    fn map(&self, source: &Cache, positions: &Tensor) -> Result<Cache>;
}

/// Identity mapper that requires source and target layouts to match exactly.
///
/// Useful as a baseline and as a placeholder for same-model cache reuse.
#[derive(Debug, Clone, Copy)]
pub struct IdentityMapper {
    layout: CacheLayout,
    source_id: &'static str,
    target_id: &'static str,
}

impl IdentityMapper {
    pub fn new(layout: CacheLayout, source_id: &'static str, target_id: &'static str) -> Self {
        Self {
            layout,
            source_id,
            target_id,
        }
    }
}

impl KVMapper for IdentityMapper {
    fn source_model_id(&self) -> &str {
        self.source_id
    }

    fn target_model_id(&self) -> &str {
        self.target_id
    }

    fn source_layout(&self) -> CacheLayout {
        self.layout
    }

    fn target_layout(&self) -> CacheLayout {
        self.layout
    }

    fn rope_configs(&self) -> Option<(RopeConfig, RopeConfig)> {
        None
    }

    fn map(&self, source: &Cache, _positions: &Tensor) -> Result<Cache> {
        let layers = source
            .layers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Cache::new(self.target_layout(), layers)
    }
}

/// A simple passthrough that copies source layers into the target layout.
///
/// Unlike `IdentityMapper`, this allows the source and target to have different
/// layer counts, as long as the per-layer KV shape matches the target layout.
/// It is a no-op mapper for experiments with same-family models of different
/// depth.
#[derive(Debug, Clone, Copy)]
pub struct PassthroughMapper {
    source: CacheLayout,
    target: CacheLayout,
    source_id: &'static str,
    target_id: &'static str,
}

impl PassthroughMapper {
    pub fn new(
        source: CacheLayout,
        target: CacheLayout,
        source_id: &'static str,
        target_id: &'static str,
    ) -> Self {
        Self {
            source,
            target,
            source_id,
            target_id,
        }
    }
}

impl KVMapper for PassthroughMapper {
    fn source_model_id(&self) -> &str {
        self.source_id
    }

    fn target_model_id(&self) -> &str {
        self.target_id
    }

    fn source_layout(&self) -> CacheLayout {
        self.source
    }

    fn target_layout(&self) -> CacheLayout {
        self.target
    }

    fn rope_configs(&self) -> Option<(RopeConfig, RopeConfig)> {
        None
    }

    fn map(&self, source: &Cache, _positions: &Tensor) -> Result<Cache> {
        if !source.layout.kv_is_matched(&self.target) {
            candle_core::bail!(
                "passthrough requires matched KV: source {:?} vs target {:?}",
                source.layout,
                self.target
            );
        }
        // For a real passthrough the target layer count is fixed; simply take
        // as many source layers as the target expects (truncation or padding is
        // left to future mappers).
        let layers: Vec<_> = source
            .layers
            .iter()
            .take(self.target.num_layers)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if layers.len() != self.target.num_layers {
            candle_core::bail!(
                "passthrough layer count mismatch: source has {} layers, target wants {}",
                source.layers.len(),
                self.target.num_layers
            );
        }
        Cache::new(self.target, layers)
    }
}

/// Experimental same-family mapper that removes source RoPE from keys and
/// re-applies target RoPE. Values are copied unchanged.
///
/// RoPE is stripped and re-applied over the full sequence in one operation:
/// `positions` must be a contiguous 0..seq_len range, matching the offset-based
/// `RotaryEmbedding::strip`/`apply` API. Cross-model compatibility is unproven.
#[derive(Debug, Clone)]
pub struct SameFamilyRoPEMapper {
    source: CacheLayout,
    target: CacheLayout,
    source_rope: RopeConfig,
    target_rope: RopeConfig,
    source_id: String,
    target_id: String,
}

impl SameFamilyRoPEMapper {
    pub fn new(
        source: CacheLayout,
        target: CacheLayout,
        source_rope: RopeConfig,
        target_rope: RopeConfig,
        source_id: impl Into<String>,
        target_id: impl Into<String>,
    ) -> Self {
        Self {
            source,
            target,
            source_rope,
            target_rope,
            source_id: source_id.into(),
            target_id: target_id.into(),
        }
    }
}

impl KVMapper for SameFamilyRoPEMapper {
    fn source_model_id(&self) -> &str {
        &self.source_id
    }

    fn target_model_id(&self) -> &str {
        &self.target_id
    }

    fn source_layout(&self) -> CacheLayout {
        self.source
    }

    fn target_layout(&self) -> CacheLayout {
        self.target
    }

    fn rope_configs(&self) -> Option<(RopeConfig, RopeConfig)> {
        Some((self.source_rope, self.target_rope))
    }

    fn map(&self, source: &Cache, positions: &Tensor) -> Result<Cache> {
        if !source.layout.kv_is_matched(&self.target) {
            candle_core::bail!(
                "same-family mapper requires matched KV: source {:?} vs target {:?}",
                source.layout,
                self.target
            );
        }
        let (first_k, _) = source
            .layers
            .first()
            .ok_or_else(|| candle_core::Error::Msg("source cache has no layers".to_string()))?;
        let dtype = first_k.dtype();
        if !matches!(dtype, DType::F32 | DType::F16) {
            candle_core::bail!(
                "same-family mapper unsupported dtype {dtype:?}: only F32 and F16 KV tensors are supported"
            );
        }

        let seq_len = positions.dim(0)?;
        let source_seq_len = first_k.dim(2)?;
        if seq_len != source_seq_len {
            candle_core::bail!(
                "positions length {seq_len} does not match source sequence length {source_seq_len}"
            );
        }
        // Stripping and re-applying RoPE uses offset 0 for the whole sequence,
        // so accepting an offset prefix would silently rotate every token by
        // the wrong amount.
        let position_values = positions.to_vec1::<u32>()?;
        if position_values
            .iter()
            .enumerate()
            .any(|(index, position)| *position != index as u32)
        {
            candle_core::bail!(
                "positions must be contiguous 0..{seq_len} for same-family RoPE mapping; got non-zero start or gap"
            );
        }

        let device = source.device();
        let source_rope = RotaryEmbedding::from_config(&self.source_rope, seq_len, dtype, &device)?;
        let target_rope = RotaryEmbedding::from_config(&self.target_rope, seq_len, dtype, &device)?;

        let layers = source
            .layers
            .iter()
            .take(self.target.num_layers)
            .map(|(k, v)| {
                // Keys carry RoPE; values do not. Strip with the source config
                // and re-apply with the target config at the same positions.
                let k = source_rope.strip(k, 0)?;
                let k = target_rope.apply(&k, 0)?;
                let v = v.clone();
                // Candle requires tensor dtype to match the declared layout.
                let k = if dtype == self.target.dtype {
                    k
                } else {
                    k.to_dtype(self.target.dtype)?
                };
                let v = if dtype == self.target.dtype {
                    v
                } else {
                    v.to_dtype(self.target.dtype)?
                };
                Ok((k, v))
            })
            .collect::<Result<Vec<_>>>()?;
        if layers.len() != self.target.num_layers {
            candle_core::bail!(
                "same-family mapper layer count mismatch: source has {} layers, target wants {}",
                source.layers.len(),
                self.target.num_layers
            );
        }
        Cache::new(self.target, layers)
    }
}

/// Registry of mappers keyed by (source_id, target_id).
#[derive(Default)]
pub struct MapperRegistry {
    mappers: std::collections::HashMap<(String, String), Box<dyn KVMapper + Send + Sync>>,
}

impl std::fmt::Debug for MapperRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapperRegistry")
            .field("pairs", &self.mappers.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl MapperRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, mapper: Box<dyn KVMapper + Send + Sync>) {
        self.mappers.insert(
            (
                mapper.source_model_id().to_string(),
                mapper.target_model_id().to_string(),
            ),
            mapper,
        );
    }

    pub fn get(&self, source_id: &str, target_id: &str) -> Option<&(dyn KVMapper + Send + Sync)> {
        self.mappers
            .get(&(source_id.to_string(), target_id.to_string()))
            .map(|m| m.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::*;

    fn dummy_cache(
        device: &Device,
        layers: usize,
        heads: usize,
        dim: usize,
        seq_len: usize,
    ) -> Cache {
        let layout = CacheLayout {
            num_layers: layers,
            num_kv_heads: heads,
            head_dim: dim,
            dtype: DType::F32,
        };
        let layers = (0..layers)
            .map(|_| {
                let k = Tensor::zeros((1, heads, seq_len, dim), DType::F32, device).unwrap();
                let v = k.clone();
                (k, v)
            })
            .collect();
        Cache::new(layout, layers).unwrap()
    }

    #[test]
    fn identity_mapper_copies_layers() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F32,
        };
        let cache = dummy_cache(&device, 2, 4, 8, 3);
        let mapper = IdentityMapper::new(layout, "src", "tgt");
        let positions = Tensor::arange(0u32, 3u32, &device).unwrap();
        let mapped = mapper.map(&cache, &positions).unwrap();
        assert_eq!(mapped.num_layers(), cache.num_layers());
        assert_eq!(mapped.layout, layout);
    }

    #[test]
    fn passthrough_mapper_matches_different_layer_count() {
        let device = Device::Cpu;
        let source = CacheLayout {
            num_layers: 16,
            num_kv_heads: 8,
            head_dim: 128,
            dtype: DType::F32,
        };
        let target = CacheLayout {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
            dtype: DType::F32,
        };
        let cache = dummy_cache(&device, 16, 8, 128, 5);
        let mapper = PassthroughMapper::new(source, target, "src", "tgt");
        let positions = Tensor::arange(0u32, 5u32, &device).unwrap();
        // Not enough source layers for target — expect error.
        assert!(mapper.map(&cache, &positions).is_err());
    }

    #[test]
    fn registry_get_returns_registered_mapper() {
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 4,
            dtype: DType::F32,
        };
        let mapper = Box::new(IdentityMapper::new(layout, "qwen3-14b", "qwen3-32b"));
        let mut registry = MapperRegistry::new();
        registry.register(mapper);
        assert!(registry.get("qwen3-14b", "qwen3-32b").is_some());
        assert!(registry.get("qwen3-32b", "qwen3-14b").is_none());
    }

    fn test_rope_config() -> RopeConfig {
        RopeConfig {
            head_dim: 8,
            rope_theta: 10_000.0,
            rope_scaling: None,
        }
    }

    fn random_cache(
        device: &Device,
        layers: usize,
        heads: usize,
        dim: usize,
        seq_len: usize,
        dtype: DType,
    ) -> Cache {
        let layout = CacheLayout {
            num_layers: layers,
            num_kv_heads: heads,
            head_dim: dim,
            dtype,
        };
        let layer_tensors = (0..layers)
            .map(|_| {
                let k = Tensor::randn(0f32, 1f32, (1, heads, seq_len, dim), device).unwrap();
                let v = Tensor::randn(0f32, 1f32, (1, heads, seq_len, dim), device).unwrap();
                if dtype == DType::F32 {
                    (k, v)
                } else {
                    (k.to_dtype(dtype).unwrap(), v.to_dtype(dtype).unwrap())
                }
            })
            .collect();
        Cache::new(layout, layer_tensors).unwrap()
    }

    #[test]
    fn same_family_mapper_rejects_unmatched_kv() {
        let device = Device::Cpu;
        let rope = test_rope_config();
        let source = CacheLayout {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 8,
            dtype: DType::F32,
        };
        let head_count_mismatch = CacheLayout {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::F32,
        };
        let head_dim_mismatch = CacheLayout {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 16,
            dtype: DType::F32,
        };
        let cache = random_cache(&device, 2, 4, 8, 3, DType::F32);
        let positions = Tensor::arange(0u32, 3u32, &device).unwrap();

        for target in [head_count_mismatch, head_dim_mismatch] {
            let mapper =
                SameFamilyRoPEMapper::new(source, target, rope, rope, "src-model", "tgt-model");
            let err = mapper.map(&cache, &positions).unwrap_err();
            assert!(
                err.to_string().contains("matched KV"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn same_family_mapper_rejects_non_zero_start_positions() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::F32,
        };
        let cache = random_cache(&device, 1, 2, 8, 5, DType::F32);
        let rope = test_rope_config();
        let mapper = SameFamilyRoPEMapper::new(layout, layout, rope, rope, "src", "tgt");
        let positions = Tensor::arange(1u32, 6u32, &device).unwrap();

        let err = mapper.map(&cache, &positions).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("contiguous"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("0.."),
            "error does not name 0..: {message}"
        );
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn rope_roundtrip_preserves_cache() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 2,
            num_kv_heads: 3,
            head_dim: 8,
            dtype: DType::F32,
        };
        let seq_len = 5;
        let cache = random_cache(&device, 2, 3, 8, seq_len, DType::F32);
        let source_rope = RopeConfig {
            rope_theta: 10_000.0,
            ..test_rope_config()
        };
        let target_rope = RopeConfig {
            rope_theta: 20_000.0,
            ..test_rope_config()
        };
        let mapper =
            SameFamilyRoPEMapper::new(layout, layout, source_rope, target_rope, "src", "tgt");
        let positions = Tensor::arange(0u32, seq_len as u32, &device).unwrap();
        let mapped = mapper.map(&cache, &positions).unwrap();

        let source_rot =
            RotaryEmbedding::from_config(&source_rope, seq_len, DType::F32, &device).unwrap();
        let target_rot =
            RotaryEmbedding::from_config(&target_rope, seq_len, DType::F32, &device).unwrap();

        assert_eq!(mapped.num_layers(), cache.num_layers());
        assert_eq!(mapped.layout, layout);
        for (original, result) in cache.layers.iter().zip(mapped.layers.iter()) {
            let expected_keys = target_rot
                .apply(&source_rot.strip(&original.0, 0).unwrap(), 0)
                .unwrap();
            let expected_diff = max_diff(&expected_keys, &result.0);
            assert!(
                expected_diff < 1e-4,
                "mapped keys diverge from strip-then-apply: {expected_diff}"
            );
            let source_diff = max_diff(&original.0, &result.0);
            assert!(
                source_diff > 1e-3,
                "different rope configs should produce different keys: {source_diff}"
            );
            let value_diff = max_diff(&original.1, &result.1);
            assert!(
                value_diff < 1e-4,
                "values changed during mapping: {value_diff}"
            );
        }
    }

    #[test]
    fn rope_roundtrip_with_identical_config_inverts() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 2,
            num_kv_heads: 3,
            head_dim: 8,
            dtype: DType::F32,
        };
        let cache = random_cache(&device, 2, 3, 8, 5, DType::F32);
        let rope = test_rope_config();
        let mapper = SameFamilyRoPEMapper::new(layout, layout, rope, rope, "src", "tgt");
        let positions = Tensor::arange(0u32, 5u32, &device).unwrap();
        let mapped = mapper.map(&cache, &positions).unwrap();

        for (original, result) in cache.layers.iter().zip(mapped.layers.iter()) {
            for (before, after) in [(&original.0, &result.0), (&original.1, &result.1)] {
                let diff = max_diff(before, after);
                assert!(diff < 1e-4, "roundtrip diff too large: {diff}");
            }
        }
    }

    #[test]
    fn registry_resolves_same_family_mapper() {
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 4,
            dtype: DType::F32,
        };
        let rope = RopeConfig {
            head_dim: 4,
            ..test_rope_config()
        };
        let mapper = Box::new(SameFamilyRoPEMapper::new(
            layout, layout, rope, rope, "src", "tgt",
        ));
        let mut registry = MapperRegistry::new();
        registry.register(mapper);

        let resolved = registry
            .get("src", "tgt")
            .expect("same-family mapper should resolve for the registered pair");
        assert_eq!(resolved.source_model_id(), "src");
        assert_eq!(resolved.target_model_id(), "tgt");
        assert!(registry.get("tgt", "src").is_none());
    }

    #[test]
    fn same_family_mapper_rejects_unsupported_dtype() {
        let device = Device::Cpu;
        let layout = CacheLayout {
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::BF16,
        };
        let cache = random_cache(&device, 1, 2, 8, 3, DType::BF16);
        let rope = test_rope_config();
        let mapper = SameFamilyRoPEMapper::new(layout, layout, rope, rope, "src", "tgt");
        let positions = Tensor::arange(0u32, 3u32, &device).unwrap();

        let err = mapper.map(&cache, &positions).unwrap_err();
        assert!(
            err.to_string().contains("unsupported dtype"),
            "unexpected error: {err}"
        );
    }
}
