//! Part-by-part encoding of the streamed sharded preview (STRA-338 size-fn).

use super::{
    File, Path, PathBuf, PreparedTensor, StagingDir, StreamedTensor, TensorDistortion, checked_offset, derived_mixed,
    gguf, gguf_f32_stream, kar_codec, kar_sample, kar_shard_plan, kar_stream_encode, open_shard,
    require_shard_unchanged, spool_raw_f32, tensor_elements,
};

type Parts = [Vec<kar_shard_plan::PartIdentity>];

pub(super) struct StreamedEncoding {
    pub(super) prepared: Vec<StreamedTensor>,
    pub(super) architecture: Option<String>,
    pub(super) maximum_relative_l2: f64,
    pub(super) tensor_distortions: Vec<TensorDistortion>,
}

pub(super) struct StreamedRun<'a> {
    pub(super) identity: &'a derived_mixed::ShardedIdentity,
    pub(super) archive_parts: &'a Parts,
    pub(super) source_dir: &'a Path,
    pub(super) staging: &'a StagingDir,
    pub(super) levels: u8,
}

/// The encoded section of one part, before it is recorded.
struct EncodedPart {
    section_bytes: u64,
    section_digest: [u8; 32],
    nested: bool,
    relative_l2: f64,
}

impl StreamedEncoding {
    fn record(
        &mut self,
        part: &kar_shard_plan::PartIdentity,
        section_path: PathBuf,
        done: EncodedPart,
    ) {
        self.maximum_relative_l2 = self.maximum_relative_l2.max(done.relative_l2);
        self.tensor_distortions.push(TensorDistortion {
            name: part.name.clone(),
            relative_l2: done.relative_l2,
            source_kind: part.source_kind,
            section_bytes: done.section_bytes,
        });
        self.prepared.push(StreamedTensor {
            prepared: PreparedTensor {
                name: part.name.clone(),
                dims: part.dimensions.clone(),
                source_digest: part.f32_sha256,
                source_offset: part.derived_offset,
                section_path,
                section_bytes: done.section_bytes,
                section_digest: done.section_digest,
            },
            nested: done.nested,
        });
    }
}

impl StreamedRun<'_> {
    pub(super) fn encode(&self, archive_tensor_count: usize) -> Result<StreamedEncoding, String> {
        let mut encoding = StreamedEncoding {
            prepared: Vec::with_capacity(archive_tensor_count),
            architecture: None,
            maximum_relative_l2: 0.0,
            tensor_distortions: Vec::with_capacity(archive_tensor_count),
        };
        let mut number = 0usize;
        for shard in &self.identity.shards {
            let mut open = open_shard(self.source_dir, shard, &mut encoding.architecture)?;
            let data_start = open.index.summary.data_start;
            for tensor in &open.index.tensors {
                let base = self.tensor_base(tensor, number, data_start)?;
                self.encode_tensor_parts(&mut open.source, &mut encoding, number, base)?;
                number += 1;
            }
            require_shard_unchanged(&open, shard)?;
        }
        Ok(encoding)
    }

    /// Checks the tensor against its identity and returns its absolute file offset.
    fn tensor_base(
        &self,
        tensor: &gguf::TensorInfo,
        number: usize,
        data_start: u64,
    ) -> Result<u64, String> {
        if tensor.dimensions.len() > 4 {
            return Err(format!(
                "{}: KAR-2 supports up to four dimensions",
                tensor.name
            ));
        }
        let elements = tensor_elements(&tensor.dimensions)?;
        let derived = &self.identity.tensors[number];
        let derived_bytes = elements
            .checked_mul(4)
            .ok_or("F32 tensor byte count overflow");
        if derived.name != tensor.name
            || derived.source_kind != tensor.kind
            || derived.derived_bytes != derived_bytes?
        {
            return Err(format!("{}: sharded tensor identity mismatch", tensor.name));
        }
        checked_offset(data_start, tensor.offset, "GGUF tensor offset overflow")
    }

    fn encode_tensor_parts(
        &self,
        source: &mut File,
        encoding: &mut StreamedEncoding,
        number: usize,
        base: u64,
    ) -> Result<(), String> {
        for part in &self.archive_parts[number] {
            let absolute =
                checked_offset(base, part.source_byte_offset, "GGUF part offset overflow")?;
            let section_path = self
                .staging
                .0
                .join(format!("{:06}.section", encoding.prepared.len()));
            let done = encode_part(source, absolute, part, &section_path, self.levels)?;
            encoding.record(part, section_path, done);
        }
        Ok(())
    }
}

/// Where the part's source bytes sit in the shard file, and how many elements they decode to.
fn part_span(absolute: u64, part: &kar_shard_plan::PartIdentity) -> gguf_f32_stream::TensorSpan {
    gguf_f32_stream::TensorSpan {
        absolute_offset: absolute,
        source_kind: part.source_kind,
        source_bytes: part.source_bytes,
        elements: part.derived_bytes / 4,
    }
}

fn encode_part(
    source: &mut File,
    absolute: u64,
    part: &kar_shard_plan::PartIdentity,
    section_path: &Path,
    levels: u8,
) -> Result<EncodedPart, String> {
    let span = part_span(absolute, part);
    let sample = kar_sample::sample_normalized(
        source,
        span,
        part.source_sha256,
        kar_sample::MAX_SAMPLE_VALUES,
    )?;
    match kar_codec::fit_topdown(&sample, levels).ok() {
        Some(calibration) => encode_nested_part(source, absolute, part, &calibration, section_path),
        None => encode_raw_part(source, absolute, part, section_path),
    }
}

fn encode_nested_part(
    source: &mut File,
    absolute: u64,
    part: &kar_shard_plan::PartIdentity,
    calibration: &kar_codec::Calibration,
    section_path: &Path,
) -> Result<EncodedPart, String> {
    let result = kar_stream_encode::encode_section(
        source,
        part_span(absolute, part),
        calibration,
        section_path,
    )?;
    if result.source_digest != part.source_sha256 || result.derived_digest != part.f32_sha256 {
        return Err(format!(
            "{}: streamed source or F32 digest mismatch",
            part.name
        ));
    }
    Ok(EncodedPart {
        section_bytes: result.bytes,
        section_digest: result.digest,
        nested: true,
        relative_l2: result.relative_l2,
    })
}

fn encode_raw_part(
    source: &mut File,
    absolute: u64,
    part: &kar_shard_plan::PartIdentity,
    section_path: &Path,
) -> Result<EncodedPart, String> {
    let result = spool_raw_f32(
        source,
        absolute,
        part.source_kind,
        part.source_bytes,
        section_path,
    )?;
    if result.0 != part.source_sha256
        || result.1 != part.f32_sha256
        || result.2 != part.derived_bytes
    {
        return Err(format!(
            "{}: streamed RAW source or F32 digest mismatch",
            part.name
        ));
    }
    Ok(EncodedPart {
        section_bytes: result.2,
        section_digest: result.1,
        nested: false,
        relative_l2: 0.0,
    })
}
