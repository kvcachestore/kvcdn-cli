//! One owner of hosted search query values and ignored-flag warnings.

use anyhow::{Result, bail};

use crate::cli::SearchArgs;
use crate::hosted::prefix::prefix_hashes;

/// A prefix hash only means something when the query has at least 64 tokens.
const MIN_PREFIX_QUERY_TOKENS: usize = 64;

/// The values sent over the Portal Seam. Token IDs are produced and hashed in
/// the CLI; the Portal receives only the three prefix digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QueryValues {
    pub(crate) model: String,
    pub(crate) prefix_64: Option<String>,
    pub(crate) prefix_256: Option<String>,
    pub(crate) prefix_512: Option<String>,
}

pub(crate) fn query_values(model: &str, tokens: &[u32]) -> Result<QueryValues> {
    if tokens.len() < MIN_PREFIX_QUERY_TOKENS {
        bail!(
            "hosted prefix search requires at least {MIN_PREFIX_QUERY_TOKENS} query tokens (got {})",
            tokens.len()
        );
    }
    let hashes = prefix_hashes(tokens);
    Ok(QueryValues {
        model: model.to_string(),
        prefix_64: hashes.prefix_64,
        prefix_256: hashes.prefix_256,
        prefix_512: hashes.prefix_512,
    })
}

/// Flags accepted by local search that have no effect in hosted mode.
/// `tree_tokens` has a CLI default, so only an explicitly supplied flag warns.
pub(crate) fn ignored_flags(args: &SearchArgs, raw_args: &[String]) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    if args.tree.is_some() {
        ignored.push("--tree");
    }
    if raw_args
        .iter()
        .any(|arg| arg == "--tree-tokens" || arg.starts_with("--tree-tokens="))
    {
        ignored.push("--tree-tokens");
    }
    if args.device.is_some() {
        ignored.push("--device");
    }
    ignored
}

pub(crate) fn warning_lines(args: &SearchArgs, raw_args: &[String]) -> Vec<String> {
    ignored_flags(args, raw_args)
        .into_iter()
        .map(|flag| format!("warning: {flag} is ignored in hosted mode"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ignored_flags, query_values, warning_lines};
    use crate::cli::SearchArgs;
    use crate::hosted::prefix::prefix_hashes;
    use crate::local::tokenize::bos_tokenizer;

    fn args(query: &str) -> SearchArgs {
        SearchArgs {
            hosted: true,
            model: "m".to_string(),
            dir: None,
            query: query.to_string(),
            tree: None,
            tree_tokens: 32,
            format: "table".to_string(),
            device: None,
            revision: None,
        }
    }

    #[test]
    fn query_values_require_at_least_64_cli_tokens() {
        let err = query_values("m", &[1, 2, 3]).unwrap_err();
        assert!(
            err.to_string().contains("at least 64"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn query_values_carry_every_prefix_level() {
        let tokens: Vec<u32> = (0..64).collect();
        let values = query_values("m", &tokens).unwrap();
        let expected = prefix_hashes(&tokens);
        assert_eq!(values.model, "m");
        assert_eq!(values.prefix_64, expected.prefix_64);
        assert_eq!(values.prefix_256, expected.prefix_256);
        assert_eq!(values.prefix_512, expected.prefix_512);
        assert!(values.prefix_64.is_some());
    }

    #[test]
    fn query_values_match_the_cli_cache_tokenizer() {
        let tokenizer = bos_tokenizer();
        let tokens = crate::local::tokenize::encode_for_cache(&tokenizer, &"a ".repeat(600))
            .expect("cache tokenization");
        let values = query_values("m", &tokens).unwrap();
        assert_eq!(
            values.prefix_64.as_deref(),
            prefix_hashes(&tokens).prefix_64.as_deref()
        );
    }

    #[test]
    fn ignored_flags_and_their_warning_lines_come_from_one_module() {
        let mut search = args("hello");
        search.tree = Some(2);
        search.device = Some(candle_core::Device::Cpu);
        let raw = vec![
            "--tree".to_string(),
            "--tree-tokens=16".to_string(),
            "--device".to_string(),
        ];
        assert_eq!(
            ignored_flags(&search, &raw),
            vec!["--tree", "--tree-tokens", "--device"]
        );
        assert_eq!(
            warning_lines(&search, &raw),
            vec![
                "warning: --tree is ignored in hosted mode".to_string(),
                "warning: --tree-tokens is ignored in hosted mode".to_string(),
                "warning: --device is ignored in hosted mode".to_string(),
            ]
        );
        assert_eq!(
            ignored_flags(&search, &[]),
            vec!["--tree", "--device"],
            "tree_tokens must only warn when explicitly supplied"
        );
        assert!(warning_lines(&args("hello"), &[]).is_empty());
    }
}
