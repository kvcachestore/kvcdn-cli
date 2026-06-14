use clap::Parser;

#[derive(Parser)]
pub struct VerifyArgs {
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    pub model: String,
    #[arg(long, default_value_t = 32)]
    pub n: usize,
    #[arg(long)]
    pub kv_path: Option<String>,
    #[arg(long)]
    pub context_file: Option<String>,
    #[arg(long, default_value = "\n\nQ: Summarize the key claim in one sentence.\nA:")]
    pub question: String,
}

#[derive(Parser)]
pub struct DiagArgs {
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    pub model: String,
    #[arg(long)]
    pub output: Option<String>,
    #[arg(long)]
    pub context_file: Option<String>,
    #[arg(long, default_value = "\n\nQ: Summarize the key claim in one sentence.\nA:")]
    pub question: String,
}

#[derive(Parser)]
pub struct BenchmarkArgs {
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    pub model: String,
    #[arg(long, value_delimiter = ',')]
    pub lengths: Option<Vec<usize>>,
    #[arg(long)]
    pub output: Option<String>,
    #[arg(long, default_value_t = 5)]
    pub reps: usize,
    #[arg(long)]
    pub context_file: Option<String>,
    #[arg(long, default_value = "\n\nQ: Summarize the key claim in one sentence.\nA:")]
    pub question: String,
    #[arg(long, value_parser = crate::model::parse_device)]
    pub device: Option<candle_core::Device>,
}

#[derive(Parser)]
pub struct PlotArgs {
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    pub model: String,
    #[arg(long)]
    pub csv_path: Option<String>,
}

#[derive(Parser)]
pub struct QuantArgs {
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    pub model: String,
    #[arg(long)]
    pub input: Option<String>,
    #[arg(long)]
    pub output: Option<String>,
    #[arg(long, default_value_t = 64)]
    pub context_tokens: usize,
    #[arg(long, default_value_t = 8)]
    pub n: usize,
    #[arg(long)]
    pub verify: bool,
    #[arg(long)]
    pub context_file: Option<String>,
    #[arg(long, default_value = "\n\nQ: Summarize the key claim in one sentence.\nA:")]
    pub question: String,
    #[arg(long, default_value = "I8")]
    pub target_dtype: String,
    #[arg(long, value_parser = crate::model::parse_device)]
    pub device: Option<candle_core::Device>,
}

#[derive(Parser)]
pub struct LoginArgs {
    #[arg(long)]
    pub no_browser: bool,
    #[arg(long)]
    pub api_url: Option<String>,
    #[arg(long)]
    pub issuer_url: Option<String>,
    #[arg(long)]
    pub client_id: Option<String>,
}

#[derive(Parser)]
pub struct LogoutArgs {}

#[derive(Parser)]
pub struct ApiKeyArgs {
    #[command(subcommand)]
    pub command: ApiKeyCommand,
}

#[derive(Parser, Clone)]
pub enum ApiKeyCommand {
    /// Save a kvcachestore API key (kv_<uuid>) encrypted on disk.
    Set {
        #[arg(value_name = "KEY")]
        key: String,
    },
    /// Check the stored (or provided) API key against the portal.
    Verify {
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        api_url: Option<String>,
    },
    /// Remove the stored API key.
    Clear,
}

#[derive(Parser)]
pub struct UploadArgs {
    pub path: String,
    #[arg(long)]
    pub name: String,
    #[arg(long)]
    pub project: Option<String>,
    #[arg(long)]
    pub api_url: Option<String>,
    #[arg(long)]
    pub issuer_url: Option<String>,
    #[arg(long)]
    pub client_id: Option<String>,
    #[arg(long)]
    pub api_key: Option<String>,
    #[arg(long, default_value = "private")]
    pub visibility: String,
}
