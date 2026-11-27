use anyhow::Result;

/// Encode `text` into token ids.
pub fn encode(
    tokenizer: &tokenizers::Tokenizer,
    text: &str,
    add_special_tokens: bool,
) -> Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, add_special_tokens)
        .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?
        .get_ids()
        .to_vec())
}

/// Encode context text exactly as it was encoded when its KV artifact was
/// uploaded. Upload (`quant`/`verify`) and hosted prefix search must share this
/// function: tokenizers that inject BOS/EOS would otherwise produce different
/// token IDs and never match their prefix hashes.
pub fn encode_for_cache(tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    encode(tokenizer, text, true)
}

/// Build a token sequence of exactly `len` tokens by repeating a fixed sentence.
pub fn context_of_length(tokenizer: &tokenizers::Tokenizer, len: usize) -> Result<Vec<u32>> {
    let sentence = "Retrieval-augmented generation reuses documents across many queries. ";
    let mut tokens = encode_for_cache(tokenizer, sentence)?;
    while tokens.len() < len {
        tokens.extend(encode(tokenizer, sentence, false)?);
    }
    tokens.truncate(len);
    Ok(tokens)
}

/// Test tokenizer that injects a BOS token whenever special tokens are enabled.
#[cfg(test)]
pub(crate) fn bos_tokenizer() -> tokenizers::Tokenizer {
    use tokenizers::processors::template::TemplateProcessing;

    let mut tokenizer = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
    let mut tokens: Vec<tokenizers::AddedToken> = ('a'..='z')
        .map(|c| tokenizers::AddedToken::from(c.to_string(), false))
        .collect();
    tokens.push(tokenizers::AddedToken::from("<s>", true));
    tokenizer.add_tokens(tokens).unwrap();
    let bos_id = tokenizer.token_to_id("<s>").unwrap();
    let processor = TemplateProcessing::builder()
        .try_single("<s> $0")
        .unwrap()
        .special_tokens(vec![("<s>", bos_id)])
        .build()
        .unwrap();
    tokenizer.with_post_processor(Some(processor));
    tokenizer
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_tokenizer() -> tokenizers::Tokenizer {
        // A minimal tokenizer with one token per lowercase letter.
        let mut tokenizer = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
        for c in 'a'..='z' {
            let _ = tokenizer.add_tokens(vec![tokenizers::AddedToken::from(c.to_string(), false)]);
        }
        tokenizer
    }

    #[test]
    fn encode_returns_ids() {
        let tokenizer = dummy_tokenizer();
        let ids = encode(&tokenizer, "hello", false).unwrap();
        assert!(!ids.is_empty());
    }

    #[test]
    fn context_of_length_exact_size() {
        let tokenizer = dummy_tokenizer();
        let ids = context_of_length(&tokenizer, 10).unwrap();
        assert_eq!(ids.len(), 10);
    }

    #[test]
    fn encode_for_cache_keeps_special_tokens() {
        let tokenizer = bos_tokenizer();
        let cached = encode_for_cache(&tokenizer, "hello").unwrap();
        assert_eq!(cached.first().copied(), tokenizer.token_to_id("<s>"));
        assert_ne!(cached, encode(&tokenizer, "hello", false).unwrap());
    }

    #[test]
    fn context_of_length_keeps_special_tokens() {
        let tokenizer = bos_tokenizer();
        let ids = context_of_length(&tokenizer, 10).unwrap();
        assert_eq!(ids.len(), 10);
        assert_eq!(ids.first().copied(), tokenizer.token_to_id("<s>"));
    }
}
