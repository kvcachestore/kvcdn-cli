use anyhow::Result;
use candle_core::Device;
use candle_nn::VarBuilder;

use crate::models::CausalLM;

pub(crate) type Loader =
    Box<dyn Fn(&std::path::Path, VarBuilder, &Device) -> Result<Box<dyn CausalLM>>>;

fn llama_loader() -> Loader {
    Box::new(|config_path, vb, device| {
        let cfg = crate::models::llama::Config::load(config_path)?;
        Ok(Box::new(crate::models::llama::ModelForCausalLM::new(
            &cfg, vb, device,
        )?))
    })
}

pub(crate) fn dispatch(architecture: &str) -> Option<Loader> {
    // Architectures that share the Llama weight-map / decoder shape.
    match architecture {
        "LlamaForCausalLM" | "MistralForCausalLM" | "MixtralForCausalLM" | "YiForCausalLM" => {
            Some(llama_loader())
        }
        "Qwen3ForCausalLM" => Some(Box::new(|config_path, vb, device| {
            let _ = device;
            let cfg = crate::models::qwen3::Config::load(config_path)?;
            Ok(Box::new(crate::models::qwen3::ModelForCausalLM::new(
                &cfg, vb,
            )?))
        })),
        "GemmaForCausalLM" | "Gemma2ForCausalLM" => Some(Box::new(|config_path, vb, device| {
            let cfg = crate::models::gemma::Config::load(config_path)?;
            Ok(Box::new(crate::models::gemma::ModelForCausalLM::new(
                &cfg, vb, device,
            )?))
        })),
        _ => None,
    }
}

fn known_unsupported(architecture: &str) -> Option<&'static str> {
    match architecture {
        "GPTBigCodeForCausalLM"
        | "MambaForCausalLM"
        | "Mamba2ForCausalLM"
        | "RWKVForCausalLM"
        | "RWKV6ForCausalLM" => Some("state-space / non-transformer"),

        "ChatGLMModel" | "ChatGLMForCausalLM" | "GLMForCausalLM" => Some("GLM / ChatGLM"),
        "KimiForCausalLM" | "MoonlightForCausalLM" | "MoonshotForCausalLM" => {
            Some("Kimi / Moonshot")
        }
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
        "GemmaForCausalLM",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_architectures_have_loaders() {
        for arch in supported_architectures() {
            assert!(dispatch(arch).is_some(), "expected a loader for {arch}",);
        }
    }

    #[test]
    fn llama_compatible_aliases_use_same_loader() {
        let names = [
            "LlamaForCausalLM",
            "MistralForCausalLM",
            "MixtralForCausalLM",
            "YiForCausalLM",
        ];
        for arch in names {
            assert!(
                dispatch(arch).is_some(),
                "expected Llama-compatible loader for {arch}",
            );
        }
    }

    #[test]
    fn known_unsupported_families_return_none() {
        let unsupported = [
            "ChatGLMModel",
            "ChatGLMForCausalLM",
            "GLMForCausalLM",
            "KimiForCausalLM",
            "MoonlightForCausalLM",
            "MoonshotForCausalLM",
            "NemotronForCausalLM",
            "PhiForCausalLM",
            "Phi3ForCausalLM",
            "Phi4ForCausalLM",
            "StableLmForCausalLM",
            "GPTNeoXForCausalLM",
            "BloomForCausalLM",
            "GPT2LMHeadModel",
            "OpenAIGPTForCausalLM",
            "MambaForCausalLM",
            "Mamba2ForCausalLM",
            "RWKVForCausalLM",
            "RWKV6ForCausalLM",
            "GPTBigCodeForCausalLM",
        ];
        for arch in unsupported {
            assert!(
                dispatch(arch).is_none(),
                "{arch} should not have a loader yet",
            );
            assert!(
                known_unsupported(arch).is_some(),
                "{arch} should be in the known-unsupported list",
            );
        }
    }

    #[test]
    fn unsupported_message_mentions_family_and_github() {
        let msg = unsupported_message("PhiForCausalLM");
        assert!(msg.contains("PhiForCausalLM"), "{msg}");
        assert!(msg.contains("Phi"), "{msg}");
        assert!(msg.contains("make an issue on GitHub"), "{msg}");
        assert!(msg.contains("LlamaForCausalLM"), "{msg}");
    }

    #[test]
    fn unknown_architecture_message_mentions_github() {
        let msg = unsupported_message("SomeRandomModelForCausalLM");
        assert!(msg.contains("SomeRandomModelForCausalLM"), "{msg}",);
        assert!(msg.contains("make an issue on GitHub"), "{msg}");
    }

    #[test]
    fn supported_architectures_list_is_stable() {
        let expected = [
            "LlamaForCausalLM",
            "MistralForCausalLM",
            "MixtralForCausalLM",
            "YiForCausalLM",
            "Qwen3ForCausalLM",
            "GemmaForCausalLM",
        ];
        assert_eq!(supported_architectures(), &expected[..]);
    }
}
