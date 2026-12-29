pub mod engine;
pub(crate) mod registry;

pub(crate) mod bloom;
pub(crate) mod cache;
pub(crate) mod chatglm;
pub(crate) mod deepseek2;
pub(crate) mod falcon;
pub(crate) mod gemma;
pub(crate) mod gemma3;
pub(crate) mod glm4;
pub(crate) mod gpt2;
pub(crate) mod granite;
pub(crate) mod granite_moe;
pub(crate) mod llama;
pub(crate) mod mamba;
pub(crate) mod mamba2;
pub(crate) mod mapper;
pub(crate) mod olmo;
pub(crate) mod phase;
pub(crate) mod phi3;
pub(crate) mod qwen2;
pub(crate) mod qwen3;
pub(crate) mod rope;
pub(crate) mod rwkv6;
pub(crate) mod stable_lm;
pub(crate) mod starcoder2;

pub use cache::{Cache, CacheLayout, KV};
pub use mapper::{IdentityMapper, KVMapper, MapperRegistry, PassthroughMapper};
pub use phase::{
    PHASE_ARTIFACT_KIND, PHASE_META_VERSION, PhaseAttentionMeta, PrefillAttentionScores,
    SparseDecodeConfig,
};
pub use rope::{Rope, RopeConfig, RopeScaling, RotaryEmbedding, rope_from_config};

use candle_core::{DType, Result, Tensor};

/// A layer-wise key/value cache exposed by causal language-model adapters.
pub type KVCache = Vec<(Tensor, Tensor)>;

/// Generic model-configuration subset used by the CLI (benchmarking, sizing,
/// metadata). Each adapter maps its architecture-specific config to this.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub num_key_value_heads: usize,
}

impl ModelConfig {
    /// Derive the cache layout this model expects/produces.
    pub fn cache_layout(&self, dtype: DType) -> CacheLayout {
        CacheLayout {
            num_layers: self.num_hidden_layers,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            dtype,
        }
    }
}

/// Trait implemented by every causal language-model adapter that supports
/// explicit KV-cache capture and restoration. This is what allows the CLI to
/// save, load, quantize, and reuse a precomputed KV cache independently of the
/// underlying architecture.
pub trait CausalLM {
    /// Run a forward pass over `input` (shape `(B, L)`) starting at the given
    /// KV-cache `offset`. Returns logits for the last token.
    fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor>;

    /// Reset the internal KV cache so the next `forward` starts from an empty
    /// prefix.
    fn clear_kv_cache(&mut self);

    /// Capture the current KV cache. Errors if `forward` has not yet been called
    /// on any layer.
    fn get_kv_cache(&self) -> Result<KVCache>;

    /// Replace the current KV cache with the supplied one. The number of layers
    /// must match the model.
    fn set_kv_cache(&mut self, cache: KVCache) -> Result<()>;

    /// Return the generic configuration for this model.
    fn config(&self) -> ModelConfig;

    /// Return the rope configuration if this model family supports
    /// position-free cache mapping. Default is `None`.
    fn rope_config(&self) -> Option<RopeConfig> {
        None
    }

    /// Return the dtype used by this model's KV tensors. Default assumes F32.
    fn kv_dtype(&self) -> DType {
        DType::F32
    }

    /// Whether this adapter supports Phase Attention scoring and sparse decode.
    fn supports_phase_attention(&self) -> bool {
        false
    }

    /// Enable or disable observation-window prefill attention score capture.
    fn set_prefill_score_window(&mut self, _window: usize) -> Result<()> {
        candle_core::bail!("prefill attention scoring is not supported for this model family")
    }

    /// Drain captured prefill observation scores from the last prefill pass.
    fn take_prefill_kv_scores(&mut self) -> Result<Option<PrefillAttentionScores>> {
        Ok(None)
    }

    /// Enable or disable query-aware sparse decode attention.
    fn set_sparse_decode(&mut self, _config: Option<SparseDecodeConfig>) -> Result<()> {
        candle_core::bail!("sparse decode is not supported for this model family")
    }
}

/// Helper extension trait for callers that want typed cache operations.
pub trait CausalLMCacheExt: CausalLM {
    /// Return the current cache as a typed `Cache` object.
    fn get_cache(&self) -> Result<Cache> {
        let layout = self.config().cache_layout(self.kv_dtype());
        let layers = self.get_kv_cache()?;
        Cache::new(layout, layers)
    }

    /// Replace the current cache from a typed `Cache` object.
    fn set_cache(&mut self, cache: Cache) -> Result<()> {
        if cache.layout.num_layers != self.config().num_hidden_layers {
            candle_core::bail!(
                "cache layer count mismatch: expected {}, got {}",
                self.config().num_hidden_layers,
                cache.layout.num_layers
            );
        }
        self.set_kv_cache(cache.layers)
    }
}

impl<T: CausalLM + ?Sized> CausalLMCacheExt for T {}
