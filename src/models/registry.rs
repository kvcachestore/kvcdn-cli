use anyhow::Result;
use candle_core::Device;
use candle_nn::VarBuilder;

use crate::models::CausalLM;

pub(crate) type Loader = Box<
    dyn Fn(&std::path::Path,
        VarBuilder,
        &Device,
    ) -> Result<Box<dyn CausalLM>>,
>;

pub(crate) fn dispatch(architecture: &str) -> Option<Loader> {
    match architecture {
        "LlamaForCausalLM" => Some(Box::new(|config_path, vb, device| {
            let cfg = crate::models::llama::Config::load(config_path)?;
            Ok(Box::new(crate::models::llama::ModelForCausalLM::new(
                &cfg,
                vb,
                device,
            )?))
        })),
        "Qwen3ForCausalLM" => Some(Box::new(|config_path, vb, device| {
            let _ = device;
            let cfg = crate::models::qwen3::Config::load(config_path)?;
            Ok(Box::new(crate::models::qwen3::ModelForCausalLM::new(
                &cfg,
                vb,
            )?))
        })),
        _ => None,
    }
}

pub(crate) fn supported_architectures() -> &'static [&'static str] {
    &["LlamaForCausalLM", "Qwen3ForCausalLM"]
}
