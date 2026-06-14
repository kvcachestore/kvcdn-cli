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

fn llama_loader() -> Loader {
    Box::new(|config_path, vb, device| {
        let cfg = crate::models::llama::Config::load(config_path)?;
        Ok(Box::new(crate::models::llama::ModelForCausalLM::new(
            &cfg,
            vb,
            device,
        )?))
    })
}

pub(crate) fn dispatch(architecture: &str) -> Option<Loader> {
    // Architectures that share the Llama weight-map / decoder shape.
    match architecture {
        "LlamaForCausalLM"
        | "MistralForCausalLM"
        | "MixtralForCausalLM"
        | "YiForCausalLM" => Some(llama_loader()),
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

fn known_unsupported(architecture: &str) -> Option<&'static str> {
    match architecture {
        "GPTBigCodeForCausalLM" | "MambaForCausalLM" | "Mamba2ForCausalLM"
        | "RWKVForCausalLM" | "RWKV6ForCausalLM" => Some("state-space / non-transformer"),
        "GemmaForCausalLM" | "Gemma2ForCausalLM" => Some("Gemma"),
        "ChatGLMModel" | "ChatGLMForCausalLM" | "GLMForCausalLM" => Some("GLM / ChatGLM"),
        "KimiForCausalLM" | "MoonlightForCausalLM" | "MoonshotForCausalLM" => Some("Kimi / Moonshot"),
        "NemotronForCausalLM" => Some("Nemotron"),
        "PhiForCausalLM" | "Phi3ForCausalLM" | "Phi4ForCausalLM" => Some("Phi"),
        "StableLmForCausalLM" => Some("StableLM"),
        "GPTNeoXForCausalLM" | "BloomForCausalLM" | "GPT2LMHeadModel" | "OpenAIGPTForCausalLM" => {
            Some("GPT-NeoX / GPT-2 / Bloom")
        }
        _ => None,
    }
}

pub(crate) fn unsupported_message(architecture: &str) -> String {
    let supported = supported_architectures().join(", ");
    if let Some(family) = known_unsupported(architecture) {
        format!(
            "{architecture} ({family}) is not yet supported.\n\
             Currently supported: {supported}.\n\
             To request this model, make an issue on GitHub."
        )
    } else {
        format!(
            "unsupported model architecture '{architecture}'\n\
             currently supported: {supported}.\n\
             To request this model, make an issue on GitHub."
        )
    }
}

pub(crate) fn supported_architectures() -> &'static [&'static str] {
    &[
        "LlamaForCausalLM",
        "MistralForCausalLM",
        "MixtralForCausalLM",
        "YiForCausalLM",
        "Qwen3ForCausalLM",
    ]
}
