use clap::Parser;

/// Default Hugging Face model used by the prefill-and-continuation commands.
const DEFAULT_MODEL: &str = "Qwen/Qwen3-0.6B";
/// Default prompt appended to prefilled context to trigger continuation generation.
const DEFAULT_QUESTION: &str = "\n\nQ: Summarize the key claim in one sentence.\nA:";

/// Shared model-selection cluster: `--model` + `--revision`.
///
/// Flattened into args that prefill/continue a saved or fresh model, so the
/// flag name, help text, and defaults stay consistent everywhere.
#[derive(clap::Args, Debug, Clone)]
#[non_exhaustive]
pub struct ModelSelection {
    /// Hugging Face model identifier (e.g. Qwen/Qwen3-0.6B).
    #[arg(long, default_value = DEFAULT_MODEL)]
    pub model: String,
    /// Hugging Face model revision (commit/branch/tag). Falls back to HF_REVISION, then the pinned default.
    #[arg(long)]
    pub revision: Option<String>,
}

/// Shared context-source cluster: `--context-file` + `--question`.
///
/// Flattened into args that prefill a long context and append a question.
#[derive(clap::Args, Debug, Clone)]
#[non_exhaustive]
pub struct ContextSource {
    /// Path to a text file containing the long context to prefill.
    #[arg(long)]
    pub context_file: Option<String>,
    /// Question appended to the context to trigger continuation generation.
    #[arg(long, default_value = DEFAULT_QUESTION)]
    pub question: String,
}

/// Internal command: load a KV artifact and run continuation generation.
/// Not intended for direct user use; invoked by the backend inference endpoint.
#[derive(Parser)]
pub struct InferArgs {
    /// Hugging Face model identifier for the artifact.
    #[arg(long)]
    pub model: String,
    /// Path to the KV artifact (or `-` to read from stdin).
    #[arg(long, default_value = "-")]
    pub input: String,
    /// Continuation prompt text.
    #[arg(long)]
    pub question: String,
    /// Number of tokens to generate.
    #[arg(long, default_value_t = 32)]
    pub n: usize,
    /// Hugging Face model revision.
    #[arg(long)]
    pub revision: Option<String>,
    /// Device to run on: cpu, cuda, or metal. Auto-selected when omitted.
    #[arg(long, value_parser = crate::models::engine::parse_device)]
    pub device: Option<candle_core::Device>,
}

/// Verify that loading a saved KV cache produces token-exact output.
#[derive(Parser)]
#[non_exhaustive]
pub struct VerifyArgs {
    #[command(flatten)]
    pub model_selection: ModelSelection,
    /// Number of continuation tokens to generate and compare.
    #[arg(long, default_value_t = 32)]
    pub n: usize,
    /// Path to read or write the KV artifact. If omitted, a temporary file is used.
    #[arg(long)]
    pub kv_path: Option<String>,
    #[command(flatten)]
    pub context_source: ContextSource,
}

/// Logits-level diagnostic comparing scratch-prefill vs. KV-cache continuation paths.
#[derive(Parser)]
#[non_exhaustive]
pub struct DiagArgs {
    #[command(flatten)]
    pub model_selection: ModelSelection,
    /// Path to write the diagnostic report. Prints to stdout if omitted.
    #[arg(long)]
    pub output: Option<String>,
    #[command(flatten)]
    pub context_source: ContextSource,
}

/// Measure full-prefill cost against resident-KV continuation speedup.
#[derive(Parser)]
#[non_exhaustive]
pub struct BenchmarkArgs {
    #[command(flatten)]
    pub model_selection: ModelSelection,
    /// Comma-separated list of context lengths (tokens) to benchmark.
    #[arg(long, value_delimiter = ',')]
    pub lengths: Option<Vec<usize>>,
    /// Path to write the CSV results. Prints summary tables if omitted.
    #[arg(long)]
    pub output: Option<String>,
    /// Number of repetitions per context length.
    #[arg(long, default_value_t = 5)]
    pub reps: usize,
    /// Path to an unquantized .kv artifact to load and time end to end.
    /// The artifact length is used; --lengths and --context-file cannot be combined with this flag.
    #[arg(long, conflicts_with_all = ["lengths", "context_file"])]
    pub artifact: Option<String>,
    #[command(flatten)]
    pub context_source: ContextSource,
    /// Device to run on: cpu, cuda, or metal. Auto-selected when omitted.
    #[arg(long, value_parser = crate::models::engine::parse_device)]
    pub device: Option<candle_core::Device>,
}

/// Plot benchmark results from a CSV file.
#[derive(Parser)]
#[non_exhaustive]
pub struct PlotArgs {
    /// Hugging Face model identifier used in the plot title and output filename.
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    pub model: String,
    /// Path to the CSV produced by `kvcdn benchmark --output`.
    #[arg(long)]
    pub csv_path: Option<String>,
    /// Path to write the PNG plot. If omitted, a timestamped PNG is created under the data dir.
    #[arg(long)]
    pub out: Option<String>,
    /// Maximum reuse count N to plot on the x-axis.
    #[arg(long, default_value_t = 1000)]
    pub max_n: usize,
}

/// Experimental: losslessly encode a raw F16/BF16 KV artifact.
#[derive(Parser, Debug)]
#[non_exhaustive]
pub struct CompressArgs {
    /// Path to the input KV artifact.
    #[arg(long)]
    pub input: String,
    /// Path to write the compressed KV artifact.
    #[arg(long)]
    pub output: String,
    /// Lossless representation: zstd (default) or loomkv-lite.
    #[arg(long, default_value = "zstd")]
    pub codec: String,
    /// Required acknowledgement that this codec is experimental.
    #[arg(long)]
    pub experimental: bool,
}

/// Quantize a KV artifact and run optional token-exact verification.
#[derive(Parser)]
#[non_exhaustive]
pub struct QuantArgs {
    #[command(flatten)]
    pub model_selection: ModelSelection,
    /// Path to the input KV artifact. If omitted, one is generated from the context.
    #[arg(long)]
    pub input: Option<String>,
    /// Path to write the quantized KV artifact.
    #[arg(long)]
    pub output: Option<String>,
    /// Number of context tokens to prefill before quantizing.
    #[arg(long, default_value_t = 64)]
    pub context_tokens: usize,
    /// Number of continuation tokens to generate when verifying.
    #[arg(long, default_value_t = 8)]
    pub n: usize,
    /// Also run token-exact verification after quantization.
    #[arg(long)]
    pub verify: bool,
    /// Subtract each layer's mean offset before quantizing (PRO-KV) so the
    /// int8 range covers the actual spread instead of the shared offset.
    #[arg(long)]
    pub pro_kv: bool,
    #[command(flatten)]
    pub context_source: ContextSource,
    /// Target dequantized dtype: F32, F16, BF16, FP8, or I8.
    #[arg(long, alias = "dtype", default_value = "F16")]
    pub target_dtype: String,
    /// Device to run on: cpu, cuda, or metal. Auto-selected when omitted.
    #[arg(long, value_parser = crate::models::engine::parse_device)]
    pub device: Option<candle_core::Device>,
}

/// StreamingLLM-style windowed variant: keep attention sinks plus a rolling
/// tail, evict the middle. Pure tensor selection; no retraining.
#[derive(Parser)]
#[non_exhaustive]
pub struct WindowArgs {
    /// Path to the input KV artifact (must be a raw, unquantized artifact).
    #[arg(long)]
    pub input: String,
    /// Path to write the windowed KV artifact. If omitted, a sibling file
    /// named `<input>.w<sinks>+<tail>.kv` is created.
    #[arg(long)]
    pub output: Option<String>,
    /// Number of leading attention-sink tokens to keep.
    #[arg(long, default_value_t = 4)]
    pub sinks: usize,
    /// Number of trailing tokens to keep.
    #[arg(long, default_value_t = 1024)]
    pub tail: usize,
}

/// Two-stage Phase Attention compression: prefill-score KV eviction plus
/// query-aware sparse decode, saved as a compacted raw `.kv` artifact.
#[derive(Parser, Debug)]
#[non_exhaustive]
pub struct PhaseAttnArgs {
    #[command(flatten)]
    pub model_selection: ModelSelection,
    #[command(flatten)]
    pub context_source: ContextSource,
    /// Path to write the compacted artifact. Defaults to `<context-stem>.phase.kv`.
    #[arg(long)]
    pub output: Option<String>,
    /// Target number of surviving context tokens per layer after prefill eviction.
    #[arg(long, default_value_t = 1024)]
    pub budget: usize,
    /// Trailing prompt tokens whose prefill queries score earlier tokens.
    #[arg(long, default_value_t = 32)]
    pub obs_window: usize,
    /// Leading sink tokens always kept per layer.
    #[arg(long, default_value_t = 4)]
    pub sinks: usize,
    /// Average-pooling kernel over prefix importance scores (1 disables pooling).
    #[arg(long, default_value_t = 7)]
    pub pool_kernel: usize,
    /// Stage-2 dynamic top-k token budget per decode step (defaults to budget / 2).
    #[arg(long)]
    pub decode_top_k: Option<usize>,
    /// Trailing cache tokens always attended densely during decode.
    #[arg(long, default_value_t = 64)]
    pub recent_tail: usize,
    /// Key summary page size for query-aware page scoring.
    #[arg(long, default_value_t = 16)]
    pub page_size: usize,
    /// Fraction of head dimensions used for approximate page scoring, in (0, 1].
    #[arg(long, default_value_t = 0.25)]
    pub head_dim_ratio: f32,
    /// Number of continuation tokens compared against full-KV continuation.
    #[arg(long, default_value_t = 32)]
    pub n: usize,
    /// Device to run on: cpu, cuda, or metal. Auto-selected when omitted.
    #[arg(long, value_parser = crate::models::engine::parse_device)]
    pub device: Option<candle_core::Device>,
    /// Output format: text or json.
    #[arg(long, default_value = "text")]
    pub format: String,
}

/// Experimental: map a saved KV artifact into another same-family model.
#[derive(Parser)]
#[non_exhaustive]
pub struct MapArgs {
    /// Path to the source KV artifact.
    #[arg(long)]
    pub input: String,
    /// Path to write the mapped KV artifact.
    #[arg(long)]
    pub output: String,
    /// Hugging Face model identifier of the target model.
    #[arg(long)]
    pub target_model: String,
    /// Acknowledge that cross-model mapping is experimental and unverified.
    #[arg(long)]
    pub experimental: bool,
}

/// Create a delta artifact: the per-layer tensor difference between two caches.
///
/// Requires an identical layout (num_layers, num_kv_heads, head_dim, dtype) and
/// token count. This is not arbitrary cache blending or reordering.
#[derive(Parser)]
#[non_exhaustive]
pub struct DeltaArgs {
    /// Path to the exact base KV artifact the delta is relative to.
    #[arg(long)]
    pub base: String,
    /// Path to the target KV artifact (same layout and token count as the base).
    #[arg(long)]
    pub target: String,
    /// Path to write the delta artifact (and its JSON sidecar).
    #[arg(long)]
    pub out: String,
}

/// Apply a delta artifact to its exact base artifact.
///
/// Requires an identical layout (num_layers, num_kv_heads, head_dim, dtype) and
/// token count. This is not arbitrary cache blending or reordering.
#[derive(Parser)]
#[non_exhaustive]
pub struct ApplyArgs {
    /// Path to the exact base KV artifact the delta was derived from.
    #[arg(long)]
    pub base: String,
    /// Path to the delta artifact to apply.
    #[arg(long)]
    pub delta: String,
    /// Path to write the reconstructed KV artifact (and its JSON sidecar).
    #[arg(long)]
    pub out: String,
}

/// Inspect an artifact sidecar for stored prompt text/tokens and unscrubbed markers.
#[derive(Parser)]
pub struct AuditArgs {
    /// Path to the KV artifact to inspect (read-only).
    #[arg(long)]
    pub input: String,
}

/// Write a new artifact with sidecar prompt text and token IDs removed.
///
/// Scrub removes sidecar text only; it does not remove information encoded in
/// KV tensors. The source artifact is left unchanged.
#[derive(Parser)]
#[non_exhaustive]
pub struct ScrubArgs {
    /// Path to the source KV artifact (left unchanged).
    #[arg(long)]
    pub input: String,
    /// Path to write the scrubbed KV artifact (must not be already certified).
    #[arg(long)]
    pub output: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn quant_args_dtype_alias() {
        let args = QuantArgs::try_parse_from(["kvcdn", "--dtype", "F16"]).unwrap();
        assert_eq!(args.target_dtype, "F16");
    }

    #[test]
    fn quant_args_target_dtype_still_works() {
        let args = QuantArgs::try_parse_from(["kvcdn", "--target-dtype", "F16"]).unwrap();
        assert_eq!(args.target_dtype, "F16");
    }

    #[test]
    fn benchmark_artifact_parses_alone() {
        let args = BenchmarkArgs::try_parse_from(["kvcdn", "--artifact", "context.kv"]).unwrap();
        assert_eq!(args.artifact.as_deref(), Some("context.kv"));
        assert_eq!(args.lengths, None);
        assert_eq!(args.context_source.context_file, None);
    }

    #[test]
    fn benchmark_artifact_conflicts_with_lengths() {
        let err = BenchmarkArgs::try_parse_from([
            "kvcdn",
            "--artifact",
            "context.kv",
            "--lengths",
            "128,256",
        ])
        .err()
        .expect("--artifact and --lengths must conflict");
        assert!(err.to_string().contains("cannot be used with"), "{err}");
    }

    #[test]
    fn benchmark_artifact_conflicts_with_context_file() {
        let err = BenchmarkArgs::try_parse_from([
            "kvcdn",
            "--artifact",
            "context.kv",
            "--context-file",
            "context.txt",
        ])
        .err()
        .expect("--artifact and --context-file must conflict");
        assert!(err.to_string().contains("cannot be used with"), "{err}");
    }

    #[test]
    fn upload_args_parse_lineage_flags() {
        let args = UploadArgs::try_parse_from([
            "kvcdn",
            "context.kv",
            "--name",
            "derived-context",
            "--parent",
            "parent-123",
            "--transform",
            "quantize:I8",
            "--source",
            "source-model",
            "--license",
            "Apache-2.0",
        ])
        .unwrap();
        assert_eq!(args.parent.as_deref(), Some("parent-123"));
        assert_eq!(args.transform.as_deref(), Some("quantize:I8"));
        assert_eq!(args.source.as_deref(), Some("source-model"));
        assert_eq!(args.license.as_deref(), Some("Apache-2.0"));

        let plain = UploadArgs::try_parse_from(["kvcdn", "context.kv", "--name", "plain"]).unwrap();
        assert_eq!(plain.parent.as_deref(), None);
        assert_eq!(plain.transform.as_deref(), None);
        assert_eq!(plain.source.as_deref(), None);
        assert_eq!(plain.license.as_deref(), None);
    }

    #[test]
    fn search_args_parse() {
        let args = SearchArgs::try_parse_from([
            "kvcdn",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--dir",
            "/tmp/kv",
            "--query",
            "hello",
            "--tree",
            "4",
            "--tree-tokens",
            "16",
        ])
        .unwrap();
        assert_eq!(args.model, "Qwen/Qwen3-0.6B");
        assert_eq!(args.dir.as_deref(), Some("/tmp/kv"));
        assert_eq!(args.query, "hello");
        assert_eq!(args.tree, Some(4));
        assert_eq!(args.tree_tokens, 16);
    }

    #[test]
    fn hosted_search_args_parse_without_dir() {
        let args = SearchArgs::try_parse_from([
            "kvcdn",
            "--hosted",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--query",
            "hello",
            "--format",
            "json",
        ])
        .unwrap();
        assert!(args.hosted);
        assert_eq!(args.model, "Qwen/Qwen3-0.6B");
        assert_eq!(args.query, "hello");
        assert_eq!(args.format, "json");
        assert_eq!(args.tree, None);
    }

    #[test]
    fn local_search_parse_still_requires_dir() {
        let err =
            SearchArgs::try_parse_from(["kvcdn", "--model", "Qwen/Qwen3-0.6B", "--query", "hello"])
                .err()
                .expect("local search must require --dir");
        assert!(err.to_string().contains("--dir"), "unexpected error: {err}");
    }

    #[test]
    fn local_search_args_remain_optional_without_hosted_flag() {
        let args = SearchArgs::try_parse_from([
            "kvcdn",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--dir",
            "/tmp/kv",
            "--query",
            "hello",
        ])
        .unwrap();
        assert!(!args.hosted);
        assert_eq!(args.tree, None);
        assert_eq!(args.tree_tokens, 32);
    }

    #[test]
    fn delta_and_apply_args_parse_long_flags() {
        let delta = DeltaArgs::try_parse_from([
            "kvcdn",
            "--base",
            "base.kv",
            "--target",
            "target.kv",
            "--out",
            "delta.kv",
        ])
        .unwrap();
        assert_eq!(delta.base, "base.kv");
        assert_eq!(delta.target, "target.kv");
        assert_eq!(delta.out, "delta.kv");

        let apply = ApplyArgs::try_parse_from([
            "kvcdn",
            "--base",
            "base.kv",
            "--delta",
            "delta.kv",
            "--out",
            "applied.kv",
        ])
        .unwrap();
        assert_eq!(apply.base, "base.kv");
        assert_eq!(apply.delta, "delta.kv");
        assert_eq!(apply.out, "applied.kv");
    }

    #[test]
    fn audit_and_scrub_args_parse_long_flags() {
        let audit = AuditArgs::try_parse_from(["kvcdn", "--input", "source.kv"]).unwrap();
        assert_eq!(audit.input, "source.kv");
        assert!(
            AuditArgs::try_parse_from(["kvcdn", "--input"]).is_err(),
            "--input is required"
        );

        let scrub =
            ScrubArgs::try_parse_from(["kvcdn", "--input", "source.kv", "--output", "scrubbed.kv"])
                .unwrap();
        assert_eq!(scrub.input, "source.kv");
        assert_eq!(scrub.output, "scrubbed.kv");
        assert!(
            ScrubArgs::try_parse_from(["kvcdn", "--input", "source.kv"]).is_err(),
            "--output is required"
        );
    }

    #[test]
    fn map_args_parse() {
        let args = MapArgs::try_parse_from([
            "kvcdn",
            "--input",
            "source.kv",
            "--output",
            "mapped.kv",
            "--target-model",
            "Qwen/Qwen3-0.6B",
            "--experimental",
        ])
        .unwrap();
        assert_eq!(args.input, "source.kv");
        assert_eq!(args.output, "mapped.kv");
        assert_eq!(args.target_model, "Qwen/Qwen3-0.6B");
        assert!(args.experimental);

        let without_opt_in = MapArgs::try_parse_from([
            "kvcdn",
            "--input",
            "source.kv",
            "--output",
            "mapped.kv",
            "--target-model",
            "Qwen/Qwen3-0.6B",
        ])
        .unwrap();
        assert!(!without_opt_in.experimental);
    }
}

/// Authenticate with the hosted KVCDN service via OIDC.
///
/// Uses the OIDC device-code flow when the issuer supports it, falling back
/// to a local callback-based authorization-code flow otherwise. The device
/// flow prints a URL and a short user code; open the URL and enter the code
/// to complete login.
#[derive(Parser)]
#[non_exhaustive]
pub struct LoginArgs {
    /// Do not open a browser; print the URL or device-code instructions.
    #[arg(long)]
    pub no_browser: bool,
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// Organization slug to use for this session. Defaults to the configured default org.
    #[arg(long)]
    pub org: Option<String>,
    /// Project slug to use for this session. Defaults to the configured default project.
    #[arg(long)]
    pub project: Option<String>,
}

/// Remove stored OIDC tokens and API key from this machine.
#[derive(Parser)]
pub struct LogoutArgs {}

/// Manage the stored KVCDN API key.
#[derive(Parser)]
pub struct ApiKeyArgs {
    #[command(subcommand)]
    pub command: ApiKeyCommand,
}

#[derive(Parser, Clone)]
pub enum ApiKeyCommand {
    /// Save a KVCDN API key (kv_<hex>) encrypted on disk.
    Set {
        /// The API key copied from the KVCDN dashboard.
        #[arg(value_name = "KEY")]
        key: String,
    },
    /// Check the stored (or provided) API key against the portal.
    Verify {
        /// API key to verify. Uses the stored key if omitted.
        #[arg(long)]
        api_key: Option<String>,
        /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
        #[arg(long)]
        api_url: Option<String>,
        /// Organization slug for the verification context. Defaults to the configured default org.
        #[arg(long)]
        org: Option<String>,
        /// Project slug for the verification context. Defaults to the configured default project.
        #[arg(long)]
        project: Option<String>,
    },
    /// Remove the stored API key.
    Clear,
}

/// Upload a KV artifact to the hosted KVCDN endpoint.
#[derive(Parser, Debug)]
#[non_exhaustive]
pub struct UploadArgs {
    /// Path to the KV artifact file produced by `kvcdn verify` or `kvcdn quant`.
    pub path: String,
    /// Name to assign to the uploaded KV artifact.
    #[arg(long)]
    pub name: String,
    /// Project slug to upload into. Defaults to the configured default project.
    #[arg(long)]
    pub project: Option<String>,
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// API key for non-interactive uploads. Falls back to KVCDN_API_KEY or the stored key.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Artifact visibility: public (fetchable without auth) or private.
    #[arg(long, default_value = "private")]
    pub visibility: String,
    /// Organization slug to upload under. Defaults to the configured default org.
    #[arg(long)]
    pub org: Option<String>,
    /// Artifact ID this context was derived from; marks the upload as a derivative.
    #[arg(long)]
    pub parent: Option<String>,
    /// Description of the transform that produced this context (e.g. `quantize:I8`).
    #[arg(long)]
    pub transform: Option<String>,
    /// Source model or dataset recorded in the certificate's provenance.
    #[arg(long)]
    pub source: Option<String>,
    /// License recorded in the certificate's provenance.
    #[arg(long)]
    pub license: Option<String>,
}

/// Delete a remote KV artifact from the hosted KVCDN endpoint.
#[derive(Parser)]
#[non_exhaustive]
pub struct DeleteArgs {
    /// Artifact ID to delete.
    pub artifact_id: String,
    /// Project slug the artifact belongs to. Defaults to the configured default project.
    #[arg(long)]
    pub project: Option<String>,
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// API key for non-interactive deletes. Falls back to KVCDN_API_KEY or the stored key.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Skip the interactive confirmation prompt.
    #[arg(long, short = 'y')]
    pub yes: bool,
    /// Organization slug the artifact belongs to. Defaults to the configured default org.
    #[arg(long)]
    pub org: Option<String>,
}

/// List remote KV artifacts in a hosted KVCDN project.
#[derive(Parser)]
#[non_exhaustive]
pub struct ListArgs {
    /// Project slug to list. Defaults to the configured default project.
    #[arg(long)]
    pub project: Option<String>,
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// API key for non-interactive listing. Falls back to KVCDN_API_KEY or the stored key.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Output format: table, json, ids.
    #[arg(long, default_value = "table")]
    pub format: String,
    /// Show extended metadata: created_at, dtype, storage_dtype, sha256.
    #[arg(long)]
    pub long: bool,
    /// Organization slug to list. Defaults to the configured default org.
    #[arg(long)]
    pub org: Option<String>,
}

/// Download a remote KV artifact from the hosted KVCDN endpoint.
#[derive(Parser)]
#[non_exhaustive]
pub struct DownloadArgs {
    /// Artifact ID to download.
    pub artifact_id: String,
    /// Path to write the downloaded KV artifact. Defaults to the artifact name in the current directory.
    #[arg(long)]
    pub output: Option<String>,
    /// Project slug the artifact belongs to. Defaults to the configured default project.
    #[arg(long)]
    pub project: Option<String>,
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// API key for non-interactive downloads. Falls back to KVCDN_API_KEY or the stored key.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Organization slug the artifact belongs to. Defaults to the configured default org.
    #[arg(long)]
    pub org: Option<String>,
}

/// Show account quota amount and utilization.
#[derive(Parser)]
#[non_exhaustive]
pub struct QuotaArgs {
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// API key for non-interactive lookup. Falls back to KVCDN_API_KEY or the stored key.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Output format: table, json.
    #[arg(long, default_value = "table")]
    pub format: String,
}

/// Show the current authenticated user and active org/project.
#[derive(Parser)]
#[non_exhaustive]
pub struct WhoamiArgs {
    /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
    #[arg(long)]
    pub api_url: Option<String>,
    /// OIDC issuer URL. Falls back to KVCDN_ISSUER_URL, then config, then default.
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// OIDC client ID. Falls back to KVCDN_CLIENT_ID, then config, then default.
    #[arg(long)]
    pub client_id: Option<String>,
    /// API key for non-interactive lookup. Falls back to KVCDN_API_KEY or the stored key.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Organization slug to use. Defaults to the configured default org.
    #[arg(long)]
    pub org: Option<String>,
    /// Project slug to use. Defaults to the configured default project.
    #[arg(long)]
    pub project: Option<String>,
}

/// Search saved KV artifacts for the longest token-prefix match.
#[derive(Parser)]
#[non_exhaustive]
pub struct SearchArgs {
    /// Search hosted artifacts instead of local `.kv` files.
    #[arg(long)]
    pub hosted: bool,
    /// Hugging Face model identifier whose artifacts to search.
    #[arg(long)]
    pub model: String,
    /// Directory to scan recursively for `.kv` artifacts. Required for local search.
    #[arg(long, required_unless_present = "hosted")]
    pub dir: Option<String>,
    /// Query prompt to match against stored artifact prefixes.
    #[arg(long)]
    pub query: String,
    /// Generate N greedy candidate continuations from the matched prefix.
    #[arg(long)]
    pub tree: Option<usize>,
    /// Number of tokens to generate per tree candidate.
    #[arg(long, default_value_t = 32)]
    pub tree_tokens: usize,
    /// Output format for the prefix-search result.
    #[arg(long, default_value = "table")]
    pub format: String,
    /// Device to run tree generation on: cpu, cuda, or metal.
    #[arg(long, value_parser = crate::models::engine::parse_device)]
    pub device: Option<candle_core::Device>,
    /// Hugging Face model revision.
    #[arg(long)]
    pub revision: Option<String>,
}

/// Operator-only administration commands.
#[derive(Parser)]
pub struct AdminArgs {
    #[command(subcommand)]
    pub command: AdminCommand,
}

#[derive(Parser)]
pub enum AdminCommand {
    /// Mint a deterministic API key for an org using the admin secret.
    MintApiKey {
        /// Organization slug to mint the key for.
        org: String,
        /// KVCDN API base URL. Falls back to KVCDN_API_URL, then config, then default.
        #[arg(long)]
        api_url: Option<String>,
        /// Admin secret bearer token. Falls back to KVCDN_ADMIN_SECRET.
        #[arg(long, env = "KVCDN_ADMIN_SECRET")]
        admin_secret: Option<String>,
    },
}
