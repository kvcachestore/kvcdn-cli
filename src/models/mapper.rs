use candle_core::{Result, Tensor};

use crate::models::cache::{Cache, CacheLayout};
use crate::models::rope::RopeConfig;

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
        let device = Device::Cpu;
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
}
