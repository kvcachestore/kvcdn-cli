use anyhow::Result;
use clap::Parser;
use kvcdn::cli::{
    AdminArgs, ApiKeyArgs, ApplyArgs, AuditArgs, BenchmarkArgs, CompressArgs, DeleteArgs,
    DeltaArgs, DiagArgs, DownloadArgs, InferArgs, ListArgs, LoginArgs, LogoutArgs, MapArgs,
    PhaseAttnArgs, PlotArgs, QuantArgs, QuotaArgs, ScrubArgs, SearchArgs, UploadArgs, VerifyArgs,
    WhoamiArgs, WindowArgs,
};
use kvcdn::cli::{AdminCommand, ApiKeyCommand};
use kvcdn::telemetry::{self, TelemetryEvent};
use kvcdn::{hosted, local};
use std::env;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(name = "kvcdn")]
#[command(
    about = "KVCDN CLI: create, verify, quantize, benchmark, and share LLM KV caches for any model or quant type"
)]
#[command(version)]
enum Cli {
    /// Verify a saved KV cache produces token-exact output.
    Verify(VerifyArgs),
    /// Compare scratch-prefill vs. KV-cache logits.
    Diag(DiagArgs),
    /// Measure prefill vs. continuation speedup.
    Benchmark(BenchmarkArgs),
    /// Plot benchmark results from a CSV.
    Plot(PlotArgs),
    /// Quantize a KV artifact and optionally verify accuracy.
    Quant(QuantArgs),
    /// Experimental: losslessly compress a raw KV artifact.
    Compress(CompressArgs),
    /// StreamingLLM-style windowed variant: keep sinks plus a rolling tail.
    Window(WindowArgs),
    /// Two-stage prefill/decode Phase Attention KV compression.
    PhaseAttn(PhaseAttnArgs),
    /// Experimental: map a KV artifact into a same-family target model.
    Map(MapArgs),
    /// Create a delta between two caches with identical layouts and token counts (not blending or reordering).
    Delta(DeltaArgs),
    /// Apply a delta to its exact base cache with the same layout and token count (not blending or reordering).
    Apply(ApplyArgs),
    /// Audit an artifact sidecar for stored prompt text/tokens (read-only).
    Audit(AuditArgs),
    /// Write a new artifact with sidecar prompt text/tokens removed; does not remove information encoded in KV tensors.
    Scrub(ScrubArgs),
    /// Authenticate with the hosted KVCDN service.
    Login(LoginArgs),
    /// Remove stored OIDC tokens and API key.
    Logout(LogoutArgs),
    /// Manage the stored KVCDN API key.
    ApiKey(ApiKeyArgs),
    /// Upload a KV artifact to KVCDN.
    Upload(UploadArgs),
    /// List remote KV artifacts in a KVCDN project.
    List(ListArgs),
    /// Download a remote KV artifact from KVCDN.
    Download(DownloadArgs),
    /// Delete a remote KV artifact from KVCDN.
    Delete(DeleteArgs),
    /// Show account quota amount and utilization.
    Quota(QuotaArgs),
    /// Show the current user and active org/project.
    Whoami(WhoamiArgs),
    /// Search saved KV artifacts by token-prefix match.
    Search(SearchArgs),
    /// Internal: run continuation generation against a loaded KV artifact.
    Infer(InferArgs),
    /// Operator-only administration commands.
    Admin(AdminArgs),
}

fn command_name(cli: &Cli) -> &'static str {
    match cli {
        Cli::Verify(_) => "verify",
        Cli::Diag(_) => "diag",
        Cli::Benchmark(_) => "benchmark",
        Cli::Plot(_) => "plot",
        Cli::Quant(_) => "quant",
        Cli::Compress(_) => "compress",
        Cli::Window(_) => "window",
        Cli::PhaseAttn(_) => "phase-attn",
        Cli::Map(_) => "map",
        Cli::Delta(_) => "delta",
        Cli::Apply(_) => "apply",
        Cli::Audit(_) => "audit",
        Cli::Scrub(_) => "scrub",
        Cli::Login(_) => "login",
        Cli::Logout(_) => "logout",
        Cli::ApiKey(_) => "api-key",
        Cli::Upload(_) => "upload",
        Cli::List(_) => "list",
        Cli::Download(_) => "download",
        Cli::Delete(_) => "delete",
        Cli::Quota(_) => "quota",
        Cli::Whoami(_) => "whoami",
        Cli::Search(_) => "search",
        Cli::Infer(_) => "infer",
        Cli::Admin(_) => "admin",
    }
}

fn run_command(cli: Cli) -> Result<()> {
    match cli {
        Cli::Verify(args) => local::verify::run(args),
        Cli::Diag(args) => local::diag::run(args),
        Cli::Benchmark(args) => local::benchmark::run(args),
        Cli::Plot(args) => local::plot::run(
            args.csv_path.as_deref(),
            args.out.as_deref(),
            args.max_n,
            &args.model,
        ),
        Cli::Quant(args) => local::quant::run(args),
        Cli::Compress(args) => local::compress::run(args),
        Cli::Window(args) => local::window::run(args),
        Cli::PhaseAttn(args) => local::phase_attn::run(args),
        Cli::Map(args) => local::map::run(args),
        Cli::Delta(args) => local::delta::run(&args.base, &args.target, &args.out),
        Cli::Apply(args) => local::delta::apply(&args.base, &args.delta, &args.out),
        Cli::Audit(args) => local::audit::run(args),
        Cli::Scrub(args) => local::audit::scrub::run(args),
        Cli::Login(args) => hosted::login::run(args),
        Cli::Logout(args) => hosted::logout::run(args),
        Cli::ApiKey(args) => match args.command {
            ApiKeyCommand::Set { key } => hosted::api_key::set(key),
            ApiKeyCommand::Verify {
                api_key,
                api_url,
                org,
                project,
            } => hosted::api_key::verify(api_key, api_url, org, project),
            ApiKeyCommand::Clear => hosted::api_key::clear(),
        },
        Cli::Upload(args) => hosted::upload::run(args),
        Cli::List(args) => hosted::list::run(args),
        Cli::Download(args) => hosted::download::run(args),
        Cli::Delete(args) => hosted::delete::run(args),
        Cli::Quota(args) => hosted::quota::run(args),
        Cli::Whoami(args) => hosted::whoami::run(args),
        Cli::Search(args) => {
            if args.hosted {
                hosted::search::run(args)
            } else {
                local::search::run(args)
            }
        }
        Cli::Infer(args) => {
            let tokens = local::infer::run(args)?;
            for token in tokens {
                println!("{token}");
            }
            Ok(())
        }
        Cli::Admin(args) => match args.command {
            AdminCommand::MintApiKey {
                org,
                api_url,
                admin_secret,
            } => hosted::admin::mint_api_key(org, api_url, admin_secret),
        },
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let start = Instant::now();
    let name = command_name(&cli);
    let result = run_command(cli);

    let api_url = env::var("KVCDN_API_URL").unwrap_or_default();
    let telemetry_enabled = env::var("KVCDN_TELEMETRY").unwrap_or_else(|_| "1".to_string()) != "0";
    if telemetry_enabled && !api_url.is_empty() {
        let event = TelemetryEvent::new(
            name,
            env!("CARGO_PKG_VERSION"),
            telemetry::duration_ms(start),
            result.is_ok(),
            result
                .as_ref()
                .err()
                .map(|e| telemetry::categorize_error(e).as_str().to_string()),
        );
        if let Some(rx) = telemetry::submit(event, api_url) {
            let _ = rx.recv_timeout(Duration::from_millis(150));
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    #[test]
    fn scrub_help_documents_sidecar_only_scope() {
        let command = Cli::command();
        let scrub = command
            .find_subcommand("scrub")
            .expect("scrub subcommand must be registered");
        let about = scrub
            .get_about()
            .map(|text| text.to_string())
            .unwrap_or_default();
        assert!(
            about.contains("does not remove information encoded in KV tensors"),
            "scrub help must state its sidecar-only scope, got: {about}"
        );
    }

    #[test]
    fn compress_args_default_to_zstd() {
        let cli = Cli::try_parse_from([
            "kvcdn",
            "compress",
            "--input",
            "in.kv",
            "--output",
            "out.kv",
            "--experimental",
        ])
        .unwrap();
        match cli {
            Cli::Compress(args) => {
                assert_eq!(args.codec, "zstd");
                assert!(args.experimental);
            }
            _ => panic!("expected Compress subcommand"),
        }
    }

    #[test]
    fn quant_args_dtype_alias() {
        let cli = Cli::try_parse_from(["kvcdn", "quant", "--dtype", "F16"]).unwrap();
        match cli {
            Cli::Quant(args) => assert_eq!(args.target_dtype, "F16"),
            _ => panic!("expected Quant subcommand"),
        }
    }

    #[test]
    fn quant_args_target_dtype_still_works() {
        let cli = Cli::try_parse_from(["kvcdn", "quant", "--target-dtype", "F16"]).unwrap();
        match cli {
            Cli::Quant(args) => assert_eq!(args.target_dtype, "F16"),
            _ => panic!("expected Quant subcommand"),
        }
    }

    #[test]
    fn search_with_hosted_flag_dispatches_to_hosted_runner() {
        let cli = Cli::try_parse_from([
            "kvcdn", "search", "--hosted", "--model", "", "--query", "hello",
        ])
        .unwrap();
        let err = run_command(cli).unwrap_err();
        assert!(
            err.to_string().contains("--model"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn cli_search_parse() {
        let cli = Cli::try_parse_from([
            "kvcdn",
            "search",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--dir",
            "/tmp/kv",
            "--query",
            "hello",
        ])
        .unwrap();
        match cli {
            Cli::Search(args) => {
                assert_eq!(args.model, "Qwen/Qwen3-0.6B");
                assert_eq!(args.dir.as_deref(), Some("/tmp/kv"));
                assert_eq!(args.query, "hello");
            }
            _ => panic!("expected Search subcommand"),
        }
    }

    #[test]
    fn cli_delta_and_apply_dispatch_with_long_flags() {
        for (argv, expected_command) in [
            (
                vec![
                    "kvcdn",
                    "delta",
                    "--base",
                    "missing-base.kv",
                    "--target",
                    "missing.kv",
                    "--out",
                    "delta.kv",
                ],
                "delta",
            ),
            (
                vec![
                    "kvcdn",
                    "apply",
                    "--base",
                    "missing-base.kv",
                    "--delta",
                    "missing.kv",
                    "--out",
                    "applied.kv",
                ],
                "apply",
            ),
        ] {
            let cli = Cli::try_parse_from(argv).unwrap();
            let name = command_name(&cli);
            assert_eq!(name, expected_command);
            let err = run_command(cli).unwrap_err().to_string();
            assert!(
                err.contains("loading base"),
                "unexpected error for {expected_command}: {err}"
            );
        }
    }

    #[test]
    fn cli_audit_and_scrub_parse_and_dispatch() {
        let audit = Cli::try_parse_from(["kvcdn", "audit", "--input", "missing-audit.kv"]).unwrap();
        assert_eq!(command_name(&audit), "audit");
        let err = run_command(audit).unwrap_err().to_string();
        assert!(
            err.contains("missing-audit.kv"),
            "audit should report the missing input, got: {err}"
        );

        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("scrubbed.kv");
        let scrub = Cli::try_parse_from([
            "kvcdn",
            "scrub",
            "--input",
            "missing-scrub-input.kv",
            "--output",
            &output.to_string_lossy(),
        ])
        .unwrap();
        assert_eq!(command_name(&scrub), "scrub");
        let err = run_command(scrub).unwrap_err().to_string();
        assert!(
            err.contains("missing-scrub-input.kv"),
            "scrub should report the missing input, got: {err}"
        );
    }

    #[test]
    fn cli_map_requires_experimental_opt_in() {
        let cli = Cli::try_parse_from([
            "kvcdn",
            "map",
            "--input",
            "source.kv",
            "--output",
            "mapped.kv",
            "--target-model",
            "Qwen/Qwen3-0.6B",
        ])
        .unwrap();
        match cli {
            Cli::Map(args) => {
                assert!(!args.experimental);
                let err = run_command(Cli::Map(args)).unwrap_err();
                assert!(
                    err.to_string().contains("--experimental"),
                    "unexpected error: {err:#}"
                );
            }
            _ => panic!("expected Map subcommand"),
        }
    }
}
