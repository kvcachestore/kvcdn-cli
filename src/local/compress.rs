//! Experimental lossless artifact compression CLI and file operations.

use std::fs;
use std::path::Path;
use std::str::FromStr;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};

use crate::cli::CompressArgs;
use crate::core::output::ensure_kv_extension;
use crate::local::certificate::{self, Certificate, Provenance};
use crate::local::kv_io::{self, KVArtifact};
use crate::local::lossless;
use crate::local::markers;
use crate::local::transform_write::{self, Tensors, TransformSpec};
use crate::local::zstd_codec;
use crate::models::KVCache;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CodecChoice {
    Zstd,
    LoomKv,
}

impl CodecChoice {
    fn as_str(self) -> &'static str {
        match self {
            Self::Zstd => "zstd",
            Self::LoomKv => "loomkv-lite",
        }
    }
}

impl FromStr for CodecChoice {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "zstd" => Ok(Self::Zstd),
            "loomkv-lite" | "loomkv" => Ok(Self::LoomKv),
            other => bail!("unsupported codec {other}; expected zstd or loomkv-lite"),
        }
    }
}

pub fn run(args: CompressArgs) -> Result<()> {
    if !args.experimental {
        bail!("kvcdn compress is experimental; pass --experimental to enable it");
    }
    let choice: CodecChoice = args.codec.parse()?;
    let output = ensure_kv_extension(Path::new(&args.output));
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    let source_nbytes = kv_io::read_kv_metadata(Path::new(&args.input))?.nbytes;
    let artifact = compress_file_with_codec(Path::new(&args.input), &output, choice)?;
    let ratio = artifact.nbytes as f64 / source_nbytes.max(1) as f64;
    let version = artifact
        .certificate
        .as_ref()
        .and_then(|cert| cert.storage_codec.as_ref())
        .map(|codec| codec.version)
        .unwrap_or(0);
    println!(
        "compressed KV artifact: {} ({} bytes, {:.1}% of source, codec {} v{})",
        output.display(),
        artifact.nbytes,
        ratio * 100.0,
        choice.as_str(),
        version
    );
    Ok(())
}

/// Default to the simplest lossless baseline that beats the reference codec on
/// measured CLI artifacts.
pub fn compress_file(input: &Path, output: &Path) -> Result<KVArtifact> {
    compress_file_with_codec(input, output, CodecChoice::Zstd)
}

/// Encode a raw float artifact losslessly and write a self-describing output.
pub fn compress_file_with_codec(
    input: &Path,
    output: &Path,
    choice: CodecChoice,
) -> Result<KVArtifact> {
    let (cache, source) = kv_io::load_kv(input, &Device::Cpu)?;
    if source.quantized && matches!(choice, CodecChoice::LoomKv) {
        bail!(
            "kvcdn compress --codec loomkv-lite does not support quantized artifacts; \
             re-encode a raw artifact instead or use --codec zstd"
        );
    }
    let dtype = cache
        .first()
        .context("cannot compress an empty KV cache")?
        .0
        .dtype();
    if matches!(choice, CodecChoice::LoomKv) && !matches!(dtype, DType::F16 | DType::BF16) {
        bail!("lossless compression supports F16 and BF16 artifacts, got {dtype:?}");
    }

    let (written, codec) = match choice {
        CodecChoice::Zstd => {
            let raw = fs::read(input)
                .with_context(|| format!("reading artifact bytes from {}", input.display()))?;
            let (payload, codec) = zstd_codec::encode_file(input, &source.dtype)?;
            let decoded = zstd_codec::decode_bytes(&payload, &codec)?;
            if decoded != raw {
                bail!("zstd round-trip changed the artifact bytes");
            }
            let written = transform_write::write_transformed_files(
                spec(&[input], output, &source, source.quantized),
                Tensors::CodecPayload(&payload, cache.len()),
            )?;
            (written, codec)
        }
        CodecChoice::LoomKv => {
            let (encoded, codec) = lossless::encode_cache(&cache)?;
            let decoded = lossless::decode_cache(&encoded, &codec)?;
            ensure_bit_exact(&cache, &decoded, dtype)?;
            let written = transform_write::write_transformed_files(
                spec(&[input], output, &source, false),
                Tensors::Encoded(&encoded),
            )?;
            (written, codec)
        }
    };

    let mut certificate = reusable_certificate(&source, &cache, source.quantized)?;
    certificate.storage_codec = Some(codec.clone());
    let (prompt_stored, scrubbed) = markers::from_artifact(&written, Some(&certificate)).wire();
    let provenance = certificate.provenance.get_or_insert_with(|| Provenance {
        source: None,
        license: None,
        transform_chain: Vec::new(),
        prompt_stored: false,
        scrubbed: false,
    });
    provenance
        .transform_chain
        .push(format!("lossless:{}:v{}", codec.name, codec.version));
    provenance.prompt_stored = prompt_stored;
    provenance.scrubbed = scrubbed;
    certificate::write_certificate(output, &certificate)?;

    kv_io::read_meta(output)?.context("compressed artifact has no sidecar after writing")
}

fn spec<'a>(
    inputs: &'a [&'a Path],
    output: &'a Path,
    source: &'a KVArtifact,
    quantized: bool,
) -> TransformSpec<'a> {
    TransformSpec {
        output,
        inputs,
        model_name: &source.model_name,
        dtype: &source.dtype,
        storage_dtype: source.storage_dtype.as_deref(),
        quantized,
        num_tokens: source.num_tokens,
        prompt: source.prompt.clone(),
        tokens: source.tokens.clone(),
        artifact_kind: source.artifact_kind.clone(),
        base_digest: None,
    }
}

fn reusable_certificate(
    source: &KVArtifact,
    cache: &KVCache,
    quantized: bool,
) -> Result<Certificate> {
    let existing = source.certificate.clone();
    if let Some(cert) = existing {
        let matches = cert.model_name == source.model_name
            && cert.dtype == source.dtype
            && cert.storage_dtype == source.storage_dtype
            && cert.quantized == quantized
            && cert.storage_codec.is_none()
            && cert.kv_layout.num_layers == cache.len();
        if matches {
            return Ok(cert);
        }
    }
    Certificate::from_layers(
        cache,
        &source.model_name,
        &source.dtype,
        source.storage_dtype.as_deref(),
        quantized,
    )
}

fn ensure_bit_exact(original: &KVCache, decoded: &KVCache, dtype: DType) -> Result<()> {
    if original.len() != decoded.len() {
        bail!("decoded cache has a different layer count");
    }
    for (idx, ((a_k, a_v), (b_k, b_v))) in original.iter().zip(decoded).enumerate() {
        for (name, a, b) in [("key", a_k, b_k), ("value", a_v, b_v)] {
            let left = tensor_bits(a, dtype)?;
            let right = tensor_bits(b, dtype)?;
            if left != right {
                bail!("decoded {name} tensor bits differ from the source at layer {idx}");
            }
        }
    }
    Ok(())
}

fn tensor_bits(tensor: &Tensor, dtype: DType) -> Result<Vec<u16>> {
    let flat = tensor.reshape((tensor.elem_count(),))?;
    Ok(match dtype {
        DType::F16 => flat
            .to_vec1::<f16>()?
            .into_iter()
            .map(|x| x.to_bits())
            .collect(),
        DType::BF16 => flat
            .to_vec1::<bf16>()?
            .into_iter()
            .map(|x| x.to_bits())
            .collect(),
        other => bail!("unexpected codec dtype {other:?}"),
    })
}
