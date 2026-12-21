//! CPU reference implementation of a LoomKV-style lossless KV artifact codec.
//!
//! The paper codes BF16 high bytes with small per-head codebooks. This module
//! generalizes that idea to F16 and BF16 tensors already produced by the CLI:
//! low bytes stay verbatim, seven frequent high bytes get 3-bit symbols, and
//! everything else falls back to an explicit raw byte. A whole tensor may also
//! fall back to raw bytes when coding would not make it smaller.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::models::KVCache;

pub const CODEC_NAME: &str = "loomkv-lite";
/// v2 entropy-codes the escape stream with zstd (KVSeal-style); v1 stored
/// escape bytes verbatim. Decoders accept both; encoders write v2.
pub const CODEC_VERSION: u8 = 2;
/// Escape-stream encoding used by v2 payloads.
pub const ESCAPE_ZSTD: u8 = 1;

const MAGIC: &[u8; 7] = b"LOOMKV1";
const MODE_RAW: u8 = 0;
const MODE_CODED: u8 = 1;
const DTYPE_F16: u8 = 1;
const DTYPE_BF16: u8 = 2;
const SYMBOL_BITS: u32 = 3;
const FREQUENT_SYMBOLS: u8 = 7;
const ESCAPE_SYMBOL: u8 = FREQUENT_SYMBOLS;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct StorageCodec {
    pub name: String,
    pub version: u8,
    /// Logical tensor dtype before encoding: `F16` or `BF16`.
    pub dtype: String,
    /// SHA-256 over the canonical encoded payload; binds codebooks and bytes.
    pub codebook_digest: String,
}

impl StorageCodec {
    pub fn new(
        name: impl Into<String>,
        version: u8,
        dtype: impl Into<String>,
        codebook_digest: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            version,
            dtype: dtype.into(),
            codebook_digest: codebook_digest.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodedTensor {
    pub bytes: Vec<u8>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedCache {
    pub layers: Vec<(EncodedTensor, EncodedTensor)>,
}

impl EncodedCache {
    /// Rebuild an encoded cache from the U8 tensors written into safetensors.
    pub fn from_u8_tensors(data: &HashMap<String, Tensor>) -> Result<Self> {
        let mut layers = Vec::new();
        let mut idx = 0;
        while let Some(k) = data.get(&format!("k_{idx}_codec")) {
            let v = data
                .get(&format!("v_{idx}_codec"))
                .with_context(|| format!("missing encoded value tensor for layer {idx}"))?;
            layers.push((
                EncodedTensor {
                    bytes: k.to_vec1::<u8>()?,
                    shape: k.dims().to_vec(),
                },
                EncodedTensor {
                    bytes: v.to_vec1::<u8>()?,
                    shape: v.dims().to_vec(),
                },
            ));
            idx += 1;
        }
        if layers.is_empty() {
            bail!("no encoded KV tensors found in artifact");
        }
        Ok(Self { layers })
    }

    /// Convert encoded bytes into U8 tensors for the shared safetensors writer.
    pub fn to_u8_tensors(&self, device: &Device) -> Result<HashMap<String, Tensor>> {
        let mut tensors = HashMap::new();
        for (idx, (k, v)) in self.layers.iter().enumerate() {
            tensors.insert(
                format!("k_{idx}_codec"),
                Tensor::from_vec(k.bytes.clone(), (k.bytes.len(),), device)?,
            );
            tensors.insert(
                format!("v_{idx}_codec"),
                Tensor::from_vec(v.bytes.clone(), (v.bytes.len(),), device)?,
            );
        }
        Ok(tensors)
    }
}

pub fn encode_cache(cache: &KVCache) -> Result<(EncodedCache, StorageCodec)> {
    let dtype = cache
        .first()
        .context("cannot encode an empty KV cache")?
        .0
        .dtype();
    let dtype_code = dtype_code(dtype)?;
    let dtype_name = dtype_name(dtype)?;

    let mut layers = Vec::with_capacity(cache.len());
    for (idx, (k, v)) in cache.iter().enumerate() {
        let k = encode_tensor(k, dtype, dtype_code)
            .with_context(|| format!("encoding key tensor for layer {idx}"))?;
        let v = encode_tensor(v, dtype, dtype_code)
            .with_context(|| format!("encoding value tensor for layer {idx}"))?;
        layers.push((k, v));
    }
    let encoded = EncodedCache { layers };
    let codec = StorageCodec::new(CODEC_NAME, CODEC_VERSION, dtype_name, digest(&encoded));
    Ok((encoded, codec))
}

pub fn decode_cache(encoded: &EncodedCache, codec: &StorageCodec) -> Result<KVCache> {
    if codec.name != CODEC_NAME {
        bail!("unsupported storage codec {}", codec.name);
    }
    if codec.version < 1 || codec.version > CODEC_VERSION {
        bail!(
            "unsupported storage codec version {} (expected 1..={CODEC_VERSION})",
            codec.version
        );
    }
    let dtype = parse_dtype_name(&codec.dtype)?;
    let actual = digest(encoded);
    if actual != codec.codebook_digest {
        bail!(
            "encoded payload digest mismatch: expected {}, got {actual}",
            codec.codebook_digest
        );
    }

    let mut layers = Vec::with_capacity(encoded.layers.len());
    for (idx, (k, v)) in encoded.layers.iter().enumerate() {
        let k = decode_tensor(&k.bytes, dtype)
            .with_context(|| format!("decoding key tensor for layer {idx}"))?;
        let v = decode_tensor(&v.bytes, dtype)
            .with_context(|| format!("decoding value tensor for layer {idx}"))?;
        layers.push((k, v));
    }
    Ok(layers)
}

fn dtype_code(dtype: DType) -> Result<u8> {
    match dtype {
        DType::F16 => Ok(DTYPE_F16),
        DType::BF16 => Ok(DTYPE_BF16),
        other => {
            bail!("unsupported storage dtype {other:?}; lossless codec supports F16 and BF16 only")
        }
    }
}

fn dtype_name(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F16 => Ok("F16"),
        DType::BF16 => Ok("BF16"),
        other => bail!("unsupported storage dtype {other:?}"),
    }
}

fn parse_dtype_name(value: &str) -> Result<DType> {
    match value {
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        other => bail!("unsupported codec dtype {other}; expected F16 or BF16"),
    }
}

fn tensor_bits(tensor: &Tensor, dtype: DType) -> Result<Vec<u16>> {
    if tensor.dtype() != dtype {
        bail!(
            "tensor dtype {:?} does not match codec dtype {dtype:?}",
            tensor.dtype()
        );
    }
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
        other => bail!("unsupported tensor dtype {other:?}"),
    })
}

fn bits_to_tensor(
    bits: Vec<u16>,
    shape: &[usize],
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let tensor = match dtype {
        DType::F16 => {
            let values: Vec<f16> = bits.into_iter().map(f16::from_bits).collect();
            Tensor::from_vec(values, shape, device)?
        }
        DType::BF16 => {
            let values: Vec<bf16> = bits.into_iter().map(bf16::from_bits).collect();
            Tensor::from_vec(values, shape, device)?
        }
        other => bail!("unsupported tensor dtype {other:?}"),
    };
    Ok(tensor)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn take_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let end = *cursor + 4;
    let raw = bytes
        .get(*cursor..end)
        .context("truncated codec header while reading u32")?;
    *cursor = end;
    Ok(u32::from_le_bytes(raw.try_into().expect("four bytes")))
}

fn take_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    let end = *cursor + 8;
    let raw = bytes
        .get(*cursor..end)
        .context("truncated codec header while reading u64")?;
    *cursor = end;
    Ok(u64::from_le_bytes(raw.try_into().expect("eight bytes")))
}

fn take_bytes<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = cursor.checked_add(len).context("codec length overflow")?;
    let raw = bytes
        .get(*cursor..end)
        .context("truncated encoded tensor payload")?;
    *cursor = end;
    Ok(raw)
}

fn codebook(values: &[u8]) -> [u8; FREQUENT_SYMBOLS as usize] {
    let mut counts = [0u64; 256];
    for value in values {
        counts[*value as usize] += 1;
    }
    let mut ranked: Vec<(u64, u8)> = counts
        .into_iter()
        .enumerate()
        .map(|(value, count)| (count, value as u8))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut result = [0u8; FREQUENT_SYMBOLS as usize];
    for (slot, (count, value)) in ranked.iter().take(FREQUENT_SYMBOLS as usize).enumerate() {
        if *count == 0 {
            break;
        }
        result[slot] = *value;
    }
    result
}

fn symbol_lookup(book: &[u8; FREQUENT_SYMBOLS as usize]) -> HashMap<u8, u8> {
    book.iter()
        .enumerate()
        .map(|(idx, value)| (*value, idx as u8))
        .collect()
}

struct BitWriter {
    current: u32,
    bits: u32,
    out: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            current: 0,
            bits: 0,
            out: Vec::new(),
        }
    }

    fn push(&mut self, symbol: u8) {
        self.current |= (symbol as u32) << self.bits;
        self.bits += SYMBOL_BITS;
        while self.bits >= 8 {
            self.out.push(self.current as u8);
            self.current >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push(self.current as u8);
        }
        self.out
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            cursor: 0,
            bit: 0,
        }
    }

    fn next(&mut self) -> Result<u8> {
        let mut value = 0u32;
        for offset in 0..SYMBOL_BITS {
            let byte = *self
                .bytes
                .get(self.cursor)
                .context("truncated symbol stream")?;
            value |= (((byte >> self.bit) & 1) as u32) << offset;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.cursor += 1;
            }
        }
        Ok(value as u8)
    }
}

struct EncodedHead {
    book: [u8; FREQUENT_SYMBOLS as usize],
    lows: Vec<u8>,
    symbols: Vec<u8>,
    escapes: Vec<u8>,
}

fn encode_head(values: &[u16]) -> EncodedHead {
    let highs: Vec<u8> = values.iter().map(|value| (*value >> 8) as u8).collect();
    let book = codebook(&highs);
    let lookup = symbol_lookup(&book);
    let lows: Vec<u8> = values.iter().map(|value| *value as u8).collect();
    let mut escapes = Vec::new();
    let mut writer = BitWriter::new();
    for high in highs {
        match lookup.get(&high) {
            Some(symbol) => writer.push(*symbol),
            None => {
                writer.push(ESCAPE_SYMBOL);
                escapes.push(high);
            }
        }
    }
    EncodedHead {
        book,
        lows,
        symbols: writer.finish(),
        escapes,
    }
}

fn head_values(bits: &[u16], dims: &[usize], head: usize) -> Result<Vec<u16>> {
    let (batch, heads, tokens, head_dim) = dims4(dims)?;
    let mut values = Vec::with_capacity(batch * tokens * head_dim);
    for b in 0..batch {
        for t in 0..tokens {
            for d in 0..head_dim {
                let idx = ((b * heads + head) * tokens + t) * head_dim + d;
                values.push(
                    *bits
                        .get(idx)
                        .context("KV tensor bit buffer has an unexpected length")?,
                );
            }
        }
    }
    Ok(values)
}

fn dims4(dims: &[usize]) -> Result<(usize, usize, usize, usize)> {
    match dims {
        [batch, heads, tokens, head_dim] => Ok((*batch, *heads, *tokens, *head_dim)),
        other => bail!("codec expects a rank-4 KV tensor, got shape {other:?}"),
    }
}

fn encode_tensor(tensor: &Tensor, dtype: DType, dtype_code: u8) -> Result<EncodedTensor> {
    let dims = tensor.dims().to_vec();
    let (_, heads, _, _) = dims4(&dims)?;
    let bits = tensor_bits(tensor, dtype)?;
    let raw_bytes: Vec<u8> = bits.iter().flat_map(|value| value.to_le_bytes()).collect();

    let heads_data: Vec<EncodedHead> = (0..heads)
        .map(|head| {
            let values = head_values(&bits, &dims, head)?;
            Ok(encode_head(&values))
        })
        .collect::<Result<_>>()?;

    let mut coded = Vec::new();
    coded.extend_from_slice(MAGIC);
    // The tensor-level format version (1 = escapes stored raw, 2 = escapes
    // entropy-coded) is written per tensor so the decoder can discriminate
    // layouts without guessing from mode.
    coded.push(CODEC_VERSION);
    coded.push(dtype_code);
    coded.push(MODE_CODED);
    push_u32(&mut coded, heads as u32);
    let per_head = (bits.len() / heads) as u64;
    push_u64(&mut coded, per_head);
    coded.push(dims.len() as u8);
    for dim in &dims {
        push_u64(&mut coded, *dim as u64);
    }
    for data in &heads_data {
        coded.extend_from_slice(&data.book);
    }
    for data in &heads_data {
        coded.extend_from_slice(&data.lows);
        push_u64(&mut coded, data.symbols.len() as u64);
        // v2 escapes the raw escape bytes through zstd; v1 stored them raw.
        // The per-head escape flag keeps the two payload layouts unambiguous.
        // The stored length is always the *decoded* escape count so the
        // decoder can validate it against the symbol stream.
        let (escapes, escape_mode) = if data.escapes.is_empty() {
            (Vec::new(), 0u8)
        } else {
            let compressed = zstd::encode_all(data.escapes.as_slice(), 3)
                .context("compressing escape stream")?;
            if compressed.len() < data.escapes.len() {
                (compressed, ESCAPE_ZSTD)
            } else {
                (data.escapes.clone(), 0u8)
            }
        };
        coded.push(escape_mode);
        // Stored length is the *decoded* escape count (validates the symbol
        // stream); the compressed slice length is stored separately so the
        // decoder knows how many payload bytes to hand to zstd.
        push_u64(&mut coded, data.escapes.len() as u64);
        push_u64(&mut coded, escapes.len() as u64);
        coded.extend_from_slice(&data.symbols);
        coded.extend_from_slice(&escapes);
    }

    let bytes = if coded.len() < raw_bytes.len() {
        coded
    } else {
        let mut raw = Vec::with_capacity(MAGIC.len() + 3 + 12 + raw_bytes.len());
        raw.extend_from_slice(MAGIC);
        raw.push(CODEC_VERSION);
        raw.push(dtype_code);
        raw.push(MODE_RAW);
        push_u32(&mut raw, heads as u32);
        push_u64(&mut raw, per_head);
        raw.push(dims.len() as u8);
        for dim in &dims {
            push_u64(&mut raw, *dim as u64);
        }
        raw.extend_from_slice(&raw_bytes);
        raw
    };
    Ok(EncodedTensor { bytes, shape: dims })
}

fn decode_tensor(bytes: &[u8], dtype: DType) -> Result<Tensor> {
    let mut cursor = 0usize;
    let magic = take_bytes(bytes, &mut cursor, MAGIC.len())?;
    if magic != MAGIC {
        bail!("encoded tensor has an invalid codec magic header");
    }
    let version = *bytes.get(cursor).context("truncated codec version")?;
    cursor += 1;
    if !(1..=CODEC_VERSION).contains(&version) {
        bail!("unsupported encoded tensor version {version}");
    }
    let stored_dtype = *bytes.get(cursor).context("truncated codec dtype")?;
    cursor += 1;
    if stored_dtype != dtype_code(dtype)? {
        bail!("encoded tensor dtype does not match the codec manifest");
    }
    let mode = *bytes.get(cursor).context("truncated codec mode")?;
    cursor += 1;
    // The tensor-level format version discriminates escape layouts: v1
    // payloads store escapes raw with no flag byte, v2 payloads carry the
    // per-head flag. Readers key off the version, not the mode.
    let has_escape_flag = version >= 2;
    let heads = take_u32(bytes, &mut cursor)? as usize;
    let per_head = take_u64(bytes, &mut cursor)? as usize;
    let rank = *bytes.get(cursor).context("truncated tensor shape header")? as usize;
    cursor += 1;
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        shape.push(take_u64(bytes, &mut cursor)? as usize);
    }
    let (batch, tensor_heads, tokens, head_dim) = dims4(&shape)?;
    if heads != tensor_heads {
        bail!("encoded head count does not match the tensor shape");
    }
    if per_head != batch * tokens * head_dim {
        bail!("encoded element count does not match the tensor shape");
    }

    let raw_bits = if mode == MODE_RAW {
        bits_from_bytes(take_bytes(bytes, &mut cursor, per_head * heads * 2)?)
    } else if mode == MODE_CODED {
        let mut books = Vec::with_capacity(heads);
        for _ in 0..heads {
            let book = take_bytes(bytes, &mut cursor, FREQUENT_SYMBOLS as usize)?;
            let mut owned = [0u8; FREQUENT_SYMBOLS as usize];
            owned.copy_from_slice(book);
            books.push(owned);
        }
        let mut all_bits = vec![0u16; heads * per_head];
        for head in 0..heads {
            let lows = take_bytes(bytes, &mut cursor, per_head)?;
            let symbols_len = take_u64(bytes, &mut cursor)? as usize;
            let escape_mode = if has_escape_flag {
                let flag = *bytes.get(cursor).context("truncated escape mode")?;
                cursor += 1;
                flag
            } else {
                0
            };
            let escapes_len = take_u64(bytes, &mut cursor)? as usize;
            // Both length fields are always present: the decoded escape count
            // (validates the symbol stream) and the stored payload length.
            let escapes_payload_len = take_u64(bytes, &mut cursor)? as usize;
            let symbols = take_bytes(bytes, &mut cursor, symbols_len)?;
            let escapes_raw = take_bytes(bytes, &mut cursor, escapes_payload_len)?;
            let escapes = if escape_mode == ESCAPE_ZSTD {
                zstd::decode_all(escapes_raw).context("decompressing escape stream")?
            } else {
                escapes_raw.to_vec()
            };
            if escapes.len() != escapes_len {
                bail!(
                    "escape stream decoded to {} bytes, expected {escapes_len}",
                    escapes.len()
                );
            }
            let mut reader = BitReader::new(symbols);
            let mut escape_cursor = 0usize;
            for i in 0..per_head {
                let symbol = reader.next()?;
                let high = if symbol == ESCAPE_SYMBOL {
                    let value = *escapes
                        .get(escape_cursor)
                        .context("truncated escape stream")?;
                    escape_cursor += 1;
                    value
                } else {
                    *books[head]
                        .get(symbol as usize)
                        .context("invalid high-byte symbol")?
                };
                let low = lows[i];
                all_bits[head * per_head + i] = low as u16 | ((high as u16) << 8);
            }
            if escape_cursor != escapes_len {
                bail!("escape stream length does not match the symbol stream");
            }
        }
        all_bits
    } else {
        bail!("unsupported encoded tensor mode {mode}");
    };

    if cursor != bytes.len() {
        bail!("trailing bytes in encoded tensor payload");
    }

    let mut ordered = vec![0u16; raw_bits.len()];
    for head in 0..heads {
        for (i, value) in head_values(&raw_bits, &shape, head)?
            .into_iter()
            .enumerate()
        {
            let b = i / (tokens * head_dim);
            let rest = i % (tokens * head_dim);
            let t = rest / head_dim;
            let d = rest % head_dim;
            let idx = ((b * heads + head) * tokens + t) * head_dim + d;
            ordered[idx] = value;
        }
    }
    bits_to_tensor(ordered, &shape, dtype, &Device::Cpu)
}

fn bits_from_bytes(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

fn digest(encoded: &EncodedCache) -> String {
    let mut hasher = Sha256::new();
    for (k, v) in &encoded.layers {
        for tensor in [k, v] {
            hasher.update((tensor.bytes.len() as u64).to_le_bytes());
            hasher.update(&tensor.bytes);
        }
    }
    hex::encode(hasher.finalize())
}
