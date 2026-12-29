//! Safe transform write Module. One owner of writes that replace tensor bytes
//! with tensors derived from an existing Artifact.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::Tensor;

use crate::local::kv_io::{self, KVArtifact};
use crate::local::lossless::EncodedCache;
use crate::models::KVCache;

/// Quantized layers are four tensors per KV layer: key scale, key values,
/// value scale, value values.
pub(crate) type QuantizedLayers = [(Tensor, Tensor, Tensor, Tensor)];

/// Tensors a transform is about to write. The Module decides how they land;
/// callers only describe what they produced.
pub(crate) enum Tensors<'a> {
    Raw(&'a KVCache),
    Quantized(&'a QuantizedLayers),
    /// PRO-KV quantized layers plus their per-layer mean offsets.
    ProQuantized(&'a QuantizedLayers, &'a [(Tensor, Tensor)]),
    Encoded(&'a EncodedCache),
    CodecPayload(&'a [u8], usize),
}

/// Sidecar values for the transformed Artifact. Everything derived from the
/// written bytes (notably `nbytes`) is filled in by the Module.
pub(crate) struct TransformSpec<'a> {
    pub output: &'a Path,
    pub inputs: &'a [&'a Path],
    pub model_name: &'a str,
    pub dtype: &'a str,
    pub storage_dtype: Option<&'a str>,
    pub quantized: bool,
    pub num_tokens: usize,
    pub prompt: Option<String>,
    pub tokens: Option<Vec<u32>>,
    pub artifact_kind: String,
    pub base_digest: Option<String>,
}

/// Seam for tensor bytes, so tests can observe the sidecar at the moment new
/// tensors land without loading a model.
pub(crate) trait TensorWriter {
    fn num_layers(&self) -> usize;
    fn write(&self, path: &Path) -> Result<()>;
}

pub(crate) struct FileTensorWriter<'a> {
    tensors: Tensors<'a>,
}

impl<'a> FileTensorWriter<'a> {
    pub fn new(tensors: Tensors<'a>) -> Self {
        Self { tensors }
    }
}

impl TensorWriter for FileTensorWriter<'_> {
    fn num_layers(&self) -> usize {
        match self.tensors {
            Tensors::Raw(cache) => cache.len(),
            Tensors::Quantized(layers) => layers.len(),
            Tensors::ProQuantized(layers, _) => layers.len(),
            Tensors::Encoded(encoded) => encoded.layers.len(),
            Tensors::CodecPayload(_, num_layers) => num_layers,
        }
    }

    fn write(&self, path: &Path) -> Result<()> {
        match self.tensors {
            Tensors::Raw(cache) => kv_io::write_raw_tensors(cache, path),
            Tensors::Quantized(layers) => kv_io::write_quantized_tensors(layers, path),
            Tensors::ProQuantized(layers, offsets) => {
                kv_io::write_pro_quantized_tensors(layers, offsets, path)
            }
            Tensors::Encoded(encoded) => kv_io::write_encoded_tensors(encoded, path),
            Tensors::CodecPayload(payload, _) => kv_io::write_codec_payload_tensors(payload, path),
        }
    }
}

/// Seam for sidecar writes. `clear_certificate` happens before tensor bytes;
/// `write_artifact` carries the derived values exactly once.
pub(crate) trait MetaWriter {
    fn clear_certificate(&self, path: &Path) -> Result<()>;
    fn write_artifact(&self, path: &Path, artifact: &KVArtifact) -> Result<()>;
}

pub(crate) struct FileMetaWriter;

impl MetaWriter for FileMetaWriter {
    fn clear_certificate(&self, path: &Path) -> Result<()> {
        let Some(mut artifact) = kv_io::read_meta(path)? else {
            return Ok(());
        };
        if artifact.certificate.is_none() {
            return Ok(());
        }
        artifact.certificate = None;
        kv_io::write_meta(path, &artifact)
    }

    fn write_artifact(&self, path: &Path, artifact: &KVArtifact) -> Result<()> {
        kv_io::write_meta(path, artifact)
    }
}

#[cfg(unix)]
pub(crate) fn same_inode(a: &Path, b: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(a), Ok(b)) => Ok(a.dev() == b.dev() && a.ino() == b.ino()),
        _ => Ok(false),
    }
}

#[cfg(not(unix))]
pub(crate) fn same_inode(_a: &Path, _b: &Path) -> std::io::Result<bool> {
    Ok(false)
}

/// A transformed output must never be the same file (or the same inode, via a
/// hard link) as one of its inputs. Shared with `scrub` for the same guard.
pub(crate) fn refuse_aliased_output(output: &Path, inputs: &[&Path]) -> Result<()> {
    for input in inputs {
        let same_file = output == *input
            || (input.exists()
                && output.exists()
                && std::fs::canonicalize(input)? == std::fs::canonicalize(output)?)
            || same_inode(input, output)?
            || same_inode(
                &KVArtifact::meta_path(input),
                &KVArtifact::meta_path(output),
            )?;
        if same_file {
            bail!(
                "transform input and output must be different paths: {} and {}",
                input.display(),
                output.display()
            );
        }
    }
    Ok(())
}

/// The single transformed-tensor write. Any claim attached to an earlier
/// Artifact at `output` is dropped before bytes are replaced, so a crash can
/// never leave new tensors paired with an old verification claim.
pub(crate) fn write_transformed<W: TensorWriter, M: MetaWriter>(
    spec: TransformSpec<'_>,
    tensors: W,
    meta: &M,
) -> Result<KVArtifact> {
    refuse_aliased_output(spec.output, spec.inputs)?;
    meta.clear_certificate(spec.output)?;
    tensors.write(spec.output)?;

    let nbytes = fs::metadata(spec.output)
        .with_context(|| format!("reading size of {}", spec.output.display()))?
        .len();
    let artifact = KVArtifact {
        phase: None,
        model_name: spec.model_name.to_string(),
        num_layers: tensors.num_layers(),
        num_tokens: spec.num_tokens,
        dtype: spec.dtype.to_string(),
        storage_dtype: spec.storage_dtype.map(str::to_string),
        nbytes,
        quantized: spec.quantized,
        prompt: spec.prompt,
        tokens: spec.tokens,
        prefix_hashes: None,
        certificate: None,
        base_digest: spec.base_digest,
        artifact_kind: spec.artifact_kind,
    };
    meta.write_artifact(spec.output, &artifact)?;
    Ok(artifact)
}

/// Production Adapter over the file system.
pub(crate) fn write_transformed_files(
    spec: TransformSpec<'_>,
    tensors: Tensors<'_>,
) -> Result<KVArtifact> {
    write_transformed(spec, FileTensorWriter::new(tensors), &FileMetaWriter)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::fs;
    use std::path::Path;
    use std::rc::Rc;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};

    use super::{
        FileMetaWriter, MetaWriter, TensorWriter, Tensors, TransformSpec, write_transformed,
        write_transformed_files,
    };
    use crate::local::certificate::{
        CERTIFICATE_SCHEMA, Certificate, KvLayout, Verification, write_certificate,
    };
    use crate::local::kv_io::{self, KVArtifact};
    use crate::models::KVCache;

    fn cache() -> KVCache {
        let dev = Device::Cpu;
        vec![(
            Tensor::zeros((1, 2, 2, 4), DType::F16, &dev).unwrap(),
            Tensor::zeros((1, 2, 2, 4), DType::F16, &dev).unwrap(),
        )]
    }

    fn certified_output(path: &Path, cache: &KVCache) -> Result<()> {
        kv_io::save_kv_with_meta(cache, path, "test-model", None, None)?;
        let cert = Certificate {
            schema: CERTIFICATE_SCHEMA,
            model_name: "test-model".to_string(),
            model_config_sha256: None,
            tokenizer_sha256: None,
            kv_layout: KvLayout {
                num_layers: cache.len(),
                num_kv_heads: 2,
                head_dim: 4,
            },
            rope: None,
            dtype: "F16".to_string(),
            storage_dtype: Some("F16".to_string()),
            quantized: false,
            storage_codec: None,
            verification: Some(Verification::token_exact(2, true)),
            provenance: None,
        };
        write_certificate(path, &cert)
    }

    fn spec<'a>(output: &'a Path, inputs: &'a [&'a Path]) -> TransformSpec<'a> {
        TransformSpec {
            output,
            inputs,
            model_name: "test-model",
            dtype: "F16",
            storage_dtype: Some("F16"),
            quantized: false,
            num_tokens: 2,
            prompt: None,
            tokens: None,
            artifact_kind: "artifact".to_string(),
            base_digest: None,
        }
    }

    struct CheckingTensorWriter<'a> {
        cache: &'a KVCache,
        saw_no_certificate: Rc<Cell<bool>>,
    }

    impl TensorWriter for CheckingTensorWriter<'_> {
        fn num_layers(&self) -> usize {
            self.cache.len()
        }

        fn write(&self, path: &Path) -> Result<()> {
            let sidecar = kv_io::read_meta(path)?.expect("sidecar exists before tensors land");
            self.saw_no_certificate.set(sidecar.certificate.is_none());
            kv_io::write_raw_tensors(self.cache, path)
        }
    }

    #[test]
    fn stale_verification_is_discarded_before_tensor_bytes_land() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("out.kv");
        let cache = cache();
        certified_output(&output, &cache)?;

        let saw_no_certificate = Rc::new(Cell::new(false));
        let written = write_transformed(
            spec(&output, &[]),
            CheckingTensorWriter {
                cache: &cache,
                saw_no_certificate: saw_no_certificate.clone(),
            },
            &FileMetaWriter,
        )?;

        assert!(
            saw_no_certificate.get(),
            "the old verification claim was still on disk when new tensors were written"
        );
        assert_eq!(written.certificate, None);
        let final_artifact = kv_io::read_kv_metadata(&output)?;
        assert_eq!(
            final_artifact.certificate.and_then(|c| c.verification),
            None,
            "stale claim survived the transform"
        );
        Ok(())
    }

    struct CountingMetaWriter {
        clears: Rc<Cell<usize>>,
        derived_writes: Rc<Cell<usize>>,
    }

    impl MetaWriter for CountingMetaWriter {
        fn clear_certificate(&self, path: &Path) -> Result<()> {
            self.clears.set(self.clears.get() + 1);
            FileMetaWriter.clear_certificate(path)
        }

        fn write_artifact(&self, path: &Path, artifact: &KVArtifact) -> Result<()> {
            self.derived_writes.set(self.derived_writes.get() + 1);
            FileMetaWriter.write_artifact(path, artifact)
        }
    }

    #[test]
    fn derived_sidecar_values_are_written_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("once.kv");
        let cache = cache();
        let clears = Rc::new(Cell::new(0));
        let derived_writes = Rc::new(Cell::new(0));

        let written = write_transformed(
            spec(&output, &[]),
            crate::local::transform_write::FileTensorWriter::new(Tensors::Raw(&cache)),
            &CountingMetaWriter {
                clears: clears.clone(),
                derived_writes: derived_writes.clone(),
            },
        )?;

        assert_eq!(clears.get(), 1, "certificate must be cleared exactly once");
        assert_eq!(
            derived_writes.get(),
            1,
            "derived sidecar values must be written once, not twice"
        );
        assert_eq!(written.nbytes, fs::metadata(&output)?.len());
        assert_eq!(written.certificate, None);
        Ok(())
    }

    #[test]
    fn aliased_and_hardlinked_outputs_are_refused() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.kv");
        let cache = cache();
        kv_io::save_kv_with_meta(&cache, &input, "test-model", None, None)?;
        let input_bytes = fs::read(&input)?;

        let err = write_transformed_files(spec(&input, &[&input]), Tensors::Raw(&cache))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("different paths"),
            "aliased output must be refused, got: {err}"
        );
        assert_eq!(
            fs::read(&input)?,
            input_bytes,
            "input tensors were modified"
        );

        #[cfg(unix)]
        {
            let hardlink = dir.path().join("hardlink.kv");
            std::fs::hard_link(&input, &hardlink)?;
            let err = write_transformed_files(spec(&hardlink, &[&input]), Tensors::Raw(&cache))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("different paths"),
                "hardlinked output must be refused, got: {err}"
            );
            assert_eq!(
                fs::read(&input)?,
                input_bytes,
                "hardlinked input tensors were modified"
            );
        }
        Ok(())
    }

    #[test]
    fn derived_fields_and_prompt_markers_survive_the_single_sidecar_write() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("fields.kv");
        let cache = cache();
        let mut spec = spec(&output, &[]);
        spec.prompt = Some("prompt".to_string());
        spec.tokens = Some(vec![]);
        spec.artifact_kind = "delta".to_string();
        spec.base_digest = Some("abcd".to_string());

        let written = write_transformed_files(spec, Tensors::Raw(&cache))?;
        let sidecar = kv_io::read_meta(&output)?.expect("sidecar");
        assert_eq!(sidecar.prompt, Some("prompt".to_string()));
        assert_eq!(sidecar.tokens, Some(vec![]));
        assert_eq!(sidecar.artifact_kind, "delta");
        assert_eq!(sidecar.base_digest.as_deref(), Some("abcd"));
        assert_eq!(sidecar.nbytes, written.nbytes);
        Ok(())
    }

    #[test]
    fn quantized_tensors_are_written_through_the_same_operation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("quantized.kv");
        let cache = cache();
        let layers = crate::local::kv_quant::quantize_kv(&cache)?;
        let mut spec = spec(&output, &[]);
        spec.quantized = true;
        spec.storage_dtype = Some("U8");

        let written = write_transformed_files(spec, Tensors::Quantized(&layers))?;
        assert!(written.quantized);
        assert_eq!(written.certificate, None);
        assert_eq!(written.nbytes, fs::metadata(&output)?.len());
        Ok(())
    }
}
