use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use kvcdn::local::certificate::{Certificate, write_certificate};
use kvcdn::local::compress::compress_file;
use kvcdn::local::compress::{CodecChoice, compress_file_with_codec};
use kvcdn::local::kv_io::{QuantDtype, load_kv, save_kv_with_meta};
use kvcdn::local::lossless::{CODEC_NAME, CODEC_VERSION, StorageCodec, decode_cache, encode_cache};
use kvcdn::local::zstd_codec::{ZSTD_CODEC_NAME, decode_bytes, encode_bytes};

fn f16_bits(tensor: &Tensor) -> Result<Vec<u16>> {
    Ok(tensor
        .reshape((tensor.elem_count(),))?
        .to_vec1::<f16>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

fn bf16_bits(tensor: &Tensor) -> Result<Vec<u16>> {
    Ok(tensor
        .reshape((tensor.elem_count(),))?
        .to_vec1::<bf16>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

fn skewed_f16() -> Result<Vec<(Tensor, Tensor)>> {
    let device = Device::Cpu;
    let values: Vec<f32> = (0..512)
        .map(|i| match i % 16 {
            0 => -1.0,
            1 => 2.0,
            2 => 0.5,
            _ => 0.0,
        })
        .collect();
    let k = Tensor::from_vec(values.clone(), (1, 2, 128, 2), &device)?.to_dtype(DType::F16)?;
    let v = Tensor::from_vec(values, (1, 2, 128, 2), &device)?.to_dtype(DType::F16)?;
    Ok(vec![(k, v)])
}

#[test]
fn f16_roundtrip_is_byte_exact() -> Result<()> {
    let cache = skewed_f16()?;
    let expected = f16_bits(&cache[0].0)?;

    let (encoded, codec) = encode_cache(&cache)?;
    assert_eq!(codec.name, CODEC_NAME);
    assert_eq!(codec.version, CODEC_VERSION);
    assert_eq!(codec.dtype, "F16");

    let decoded = decode_cache(&encoded, &codec)?;
    let actual = f16_bits(&decoded[0].0)?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn bf16_roundtrip_is_byte_exact() -> Result<()> {
    let device = Device::Cpu;
    let values: Vec<f32> = (0..256)
        .map(|i| match i % 8 {
            0 => 1.0,
            1 => -2.0,
            2 => 0.25,
            _ => 0.0,
        })
        .collect();
    let k = Tensor::from_vec(values.clone(), (1, 2, 64, 2), &device)?.to_dtype(DType::BF16)?;
    let v = Tensor::from_vec(values, (1, 2, 64, 2), &device)?.to_dtype(DType::BF16)?;
    let cache = vec![(k, v)];

    let expected = bf16_bits(&cache[0].1)?;

    let (encoded, codec) = encode_cache(&cache)?;
    assert_eq!(codec.dtype, "BF16");
    let decoded = decode_cache(&encoded, &codec)?;
    let actual = bf16_bits(&decoded[0].1)?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn digest_mismatch_is_rejected() -> Result<()> {
    let cache = skewed_f16()?;
    let (encoded, mut codec) = encode_cache(&cache)?;
    codec.codebook_digest = "deadbeef".to_string();

    let err =
        decode_cache(&encoded, &codec).expect_err("decoder must reject a codec digest mismatch");
    assert!(err.to_string().contains("digest"));
    Ok(())
}

#[test]
fn compressed_artifact_loads_back_byte_exact() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("raw.kv");
    let output = dir.path().join("compressed.kv");
    let cache = skewed_f16()?;
    let expected = f16_bits(&cache[0].0)?;
    save_kv_with_meta(&cache, &input, "test-model", None, None)?;

    let artifact = compress_file(&input, &output)?;
    let codec = artifact
        .certificate
        .as_ref()
        .and_then(|cert| cert.storage_codec.as_ref())
        .expect("compressed artifact has codec metadata");
    assert_eq!(codec.name, ZSTD_CODEC_NAME);
    assert_eq!(artifact.dtype, "F16");
    assert!(!artifact.quantized);

    let (decoded, _) = load_kv(&output, &Device::Cpu)?;
    assert_eq!(f16_bits(&decoded[0].0)?, expected);
    assert_eq!(f16_bits(&decoded[0].1)?, f16_bits(&cache[0].1)?);
    Ok(())
}

#[test]
fn loomkv_reference_artifact_loads_back_byte_exact() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("raw.kv");
    let output = dir.path().join("loomkv.kv");
    let cache = skewed_f16()?;
    save_kv_with_meta(&cache, &input, "test-model", None, None)?;

    let artifact = compress_file_with_codec(&input, &output, CodecChoice::LoomKv)?;
    let codec = artifact
        .certificate
        .as_ref()
        .and_then(|cert| cert.storage_codec.as_ref())
        .expect("compressed artifact has codec metadata");
    assert_eq!(codec.name, CODEC_NAME);
    assert_eq!(codec.version, CODEC_VERSION);

    let (decoded, _) = load_kv(&output, &Device::Cpu)?;
    assert_eq!(f16_bits(&decoded[0].0)?, f16_bits(&cache[0].0)?);
    Ok(())
}

#[test]
fn loomkv_v2_shrinks_skewed_cache_with_many_escapes() -> Result<()> {
    // A cache with many distinct high bytes forces a large escape stream;
    // the v2 zstd-coded escapes must still round-trip bit-exactly and beat
    // the raw byte count.
    let device = Device::Cpu;
    let mut values = Vec::with_capacity(4096);
    for i in 0..4096u16 {
        // Spread exponents across many high bytes to stress escapes.
        let high = 0x30 + (i % 60);
        let low = i % 256;
        values.push((high << 8) | low);
    }
    let k_bits: Vec<bf16> = values.clone().into_iter().map(bf16::from_bits).collect();
    let v_bits: Vec<bf16> = values.into_iter().map(bf16::from_bits).collect();
    let k = Tensor::from_vec(k_bits, (1, 2, 64, 32), &device)?;
    let v = Tensor::from_vec(v_bits, (1, 2, 64, 32), &device)?;
    let cache = vec![(k, v)];

    let (encoded, codec) = encode_cache(&cache)?;
    assert_eq!(codec.version, CODEC_VERSION);
    let decoded = decode_cache(&encoded, &codec)?;
    assert_eq!(bf16_bits(&decoded[0].0)?, bf16_bits(&cache[0].0)?);

    // The coded payload must be smaller than the raw 2 bytes/element.
    let raw_len: usize = encoded
        .layers
        .iter()
        .map(|(k, v)| k.bytes.len() + v.bytes.len())
        .sum();
    assert!(
        raw_len < cache[0].0.elem_count() * 2 * 2,
        "coded payload {raw_len} did not beat raw bytes"
    );
    Ok(())
}

#[test]
fn raw_resave_drops_stale_codec_certificate() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("raw.kv");
    let cache = skewed_f16()?;
    let artifact = save_kv_with_meta(&cache, &path, "test-model", None, None)?;
    let mut cert = Certificate::from_layers(
        &cache,
        "test-model",
        &artifact.dtype,
        artifact.storage_dtype.as_deref(),
        false,
    )?;
    cert.storage_codec = Some(StorageCodec::new(CODEC_NAME, CODEC_VERSION, "F16", "stale"));
    write_certificate(&path, &cert)?;

    let artifact = save_kv_with_meta(&cache, &path, "test-model", None, None)?;
    assert!(
        artifact.certificate.is_none(),
        "raw bytes must not inherit codec metadata"
    );
    Ok(())
}

#[test]
fn zstd_payload_digest_mismatch_is_rejected() -> Result<()> {
    let (payload, mut codec) = encode_bytes(b"safetensors bytes", "F16")?;
    assert_eq!(codec.name, ZSTD_CODEC_NAME);
    codec.codebook_digest = "deadbeef".to_string();

    let err = decode_bytes(&payload, &codec).expect_err("decoder must reject a bad digest");
    assert!(err.to_string().contains("digest"));
    Ok(())
}

#[test]
fn unsupported_float_dtype_is_rejected() -> Result<()> {
    let device = Device::Cpu;
    let k = Tensor::from_vec(vec![1.0f32; 16], (1, 2, 4, 2), &device)?;
    let v = Tensor::from_vec(vec![0.0f32; 16], (1, 2, 4, 2), &device)?;
    let err = encode_cache(&vec![(k, v)]).expect_err("F32 is outside the reference codec scope");
    assert!(err.to_string().contains("unsupported"));
    Ok(())
}

fn quantized_artifact(dir: &std::path::Path, name: &str) -> Result<()> {
    let device = Device::Cpu;
    let values: Vec<f32> = (0..512).map(|i| (i as f32 / 64.0) - 4.0).collect();
    let k = Tensor::from_vec(values.clone(), (1, 2, 128, 2), &device)?.to_dtype(DType::F16)?;
    let v = Tensor::from_vec(values, (1, 2, 128, 2), &device)?.to_dtype(DType::F16)?;
    let cache = vec![(k, v)];
    let quantized = kvcdn::local::kv_quant::quantize_kv(&cache)?;
    kvcdn::local::kv_io::save_quantized_kv(
        &quantized,
        dir.join(name),
        "q-model",
        QuantDtype::Int8,
    )?;
    Ok(())
}

#[test]
fn zstd_compresses_quantized_artifacts_and_preserves_quantized_flag() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("q.kv");
    let output = dir.path().join("q.zstd.kv");
    quantized_artifact(dir.path(), "q.kv")?;
    let source_nbytes = std::fs::metadata(&input)?.len();

    let artifact = compress_file(&input, &output)?;
    assert!(
        artifact.quantized,
        "zstd output must stay flagged quantized"
    );
    assert!(
        artifact.nbytes < source_nbytes,
        "zstd did not shrink the artifact"
    );
    let codec = artifact
        .certificate
        .as_ref()
        .and_then(|cert| cert.storage_codec.as_ref())
        .expect("compressed artifact has codec metadata");
    assert_eq!(codec.name, ZSTD_CODEC_NAME);

    // The decoded cache must dequantize to the same values as the source.
    let (decoded, decoded_meta) = load_kv(&output, &Device::Cpu)?;
    let (source, _) = load_kv(&input, &Device::Cpu)?;
    assert!(decoded_meta.quantized);
    assert_eq!(decoded.len(), source.len());
    for (a, b) in decoded.iter().zip(source.iter()) {
        let err = (a.0.to_dtype(DType::F32)? - b.0.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            err < 1e-6,
            "dequantized values diverged after zstd round-trip: {err}"
        );
    }
    Ok(())
}

#[test]
fn loomkv_rejects_quantized_artifacts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("q.kv");
    let output = dir.path().join("q.loomkv.kv");
    quantized_artifact(dir.path(), "q.kv")?;

    let err = compress_file_with_codec(&input, &output, CodecChoice::LoomKv)
        .expect_err("loomkv-lite must refuse quantized artifacts");
    assert!(
        err.to_string().contains("quantized"),
        "unexpected error: {err}"
    );
    Ok(())
}
