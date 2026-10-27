//! Opt-in transport only. The original digest/index gates still own admission.
use super::*;
use crate::qwen4exp::ProvisionalExpertSource;

pub(crate) fn open_expert_capture(
    path: &Path,
    expected_digest: &str,
    retained_kar: Option<&File>,
) -> Result<(VerifiedGgufFile, ProvisionalExpertSource)> {
    open_with_capture(path, expected_digest, |index| {
        ProvisionalExpertSource::prepare(index, retained_kar)
    })
}

fn open_with_capture(
    path: &Path,
    expected_digest: &str,
    prepare: impl FnOnce(&TensorIndex) -> ProvisionalExpertSource,
) -> Result<(VerifiedGgufFile, ProvisionalExpertSource)> {
    let expected_digest = parse_artifact_digest(expected_digest)?;
    if !std::fs::metadata(path)?.is_file() {
        return Err("GGUF source must be a regular file".into());
    }
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err("GGUF source must be a regular file".into());
    }
    let size = metadata.len();
    // Provisional parsing grants no source authority. Its failure is deferred,
    // and the original strict index is parsed independently AFTER full SHA.
    let mut capture = match read_provisional_index(&mut file, size, true) {
        Ok(index) => prepare(&index),
        Err(_) => ProvisionalExpertSource::geometry_failure(),
    };
    let mut digest = Sha256::new();
    let mut position = 0u64;
    stream_file_span(&mut file, 0, size, |chunk| {
        digest.update(chunk);
        capture.observe(position, chunk);
        position += chunk.len() as u64; // bounded by the unchanged stream span
        Ok(())
    })?;
    let actual_digest: [u8; 32] = digest.finalize().into();
    if actual_digest != expected_digest {
        return Err("GGUF artifact SHA256 mismatch".into());
    }
    if file.metadata()?.len() != size {
        return Err("GGUF source size changed during verification".into());
    }
    let index = read_index_file(&mut file, size, true)?;
    if file.metadata()?.len() != size {
        return Err("GGUF source size changed during indexing".into());
    }
    let mut verified = VerifiedGgufFile {
        file,
        index,
        artifact_sha256: actual_digest,
        resident_source_id: None,
    };
    capture.bind_verified(&mut verified);
    Ok((verified, capture))
}

// Bounded provisional header parse only; final authority remains the untouched
// strict parser after SHA. Large/malformed layouts only defer capture refusal.
fn read_provisional_index(file: &mut File, size: u64, strict: bool) -> Result<TensorIndex> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size.min(64 * 1024 * 1024));
    if cursor.take(4)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    if cursor.u32()? != 3 {
        return Err("only GGUF v3 is supported".into());
    }
    let tensors = cursor.u64()?;
    let metadata = cursor.u64()?;
    if tensors != 1223 || metadata > 65_536 {
        return Err("unreasonable GGUF header count".into());
    }
    let mut architecture = None;
    let mut split_no = None;
    let mut split_count = None;
    let mut split_tensors_count = None;
    let mut alignment = 32u64;
    let mut keys = HashSet::new();
    for _ in 0..metadata {
        let key = cursor.string()?;
        if !keys.insert(key.clone()) {
            return Err(format!("duplicate GGUF metadata key: {key}").into());
        }
        let kind = cursor.u32()?;
        match (key.as_str(), kind) {
            ("general.architecture", 8) => architecture = Some(cursor.string()?),
            ("general.alignment", 4) => alignment = u64::from(cursor.u32()?),
            ("split.no", 2) => split_no = Some(u64::from(cursor.u16()?)),
            ("split.count", 2) => split_count = Some(u64::from(cursor.u16()?)),
            ("split.tensors.count", 5) => {
                let count = cursor.u32()?;
                if count > i32::MAX as u32 {
                    return Err("negative GGUF split tensor count".into());
                }
                split_tensors_count = Some(u64::from(count));
            }
            ("split.no" | "split.count" | "split.tensors.count", _) => {
                return Err("GGUF split metadata has an invalid integer type".into());
            }
            _ => cursor.skip_value(kind)?,
        }
    }
    if !alignment.is_power_of_two() || alignment > 4096 {
        return Err("invalid GGUF alignment".into());
    }
    let mut types = BTreeMap::new();
    let mut names = HashSet::new();
    let mut tensor_index = Vec::with_capacity(tensors as usize);
    for _ in 0..tensors {
        let name = cursor.string()?;
        if !names.insert(name.clone()) {
            return Err("duplicate GGUF tensor name".into());
        }
        let dimensions = cursor.u32()?;
        if !(1..=8).contains(&dimensions) {
            return Err("invalid GGUF tensor dimensions".into());
        }
        let mut shape = Vec::with_capacity(dimensions as usize);
        for _ in 0..dimensions {
            let dim = cursor.u64()?;
            if dim == 0 {
                return Err("zero GGUF tensor dimension".into());
            }
            shape.push(dim);
        }
        let kind = cursor.u32()?;
        let offset = cursor.u64()?;
        *types.entry(kind).or_insert(0) += 1;
        tensor_index.push(TensorInfo {
            name,
            dimensions: shape,
            kind,
            offset,
            bytes: 0,
        });
    }
    let header_end = cursor.position()?;
    let data_start = header_end
        .checked_add(alignment - 1)
        .ok_or("GGUF header offset overflow")?
        / alignment
        * alignment;
    if data_start > size {
        return Err("GGUF data section is truncated".into());
    }
    for tensor in &tensor_index {
        if tensor.offset % alignment != 0
            || data_start
                .checked_add(tensor.offset)
                .is_none_or(|start| start >= size)
        {
            return Err("GGUF tensor offset is out of bounds or unaligned".into());
        }
    }
    if strict {
        let mut positions = (0..tensor_index.len()).collect::<Vec<_>>();
        if positions.is_empty() {
            return Err("GGUF has no tensors to index".into());
        }
        positions.sort_unstable_by_key(|&index| tensor_index[index].offset);
        if tensor_index[positions[0]].offset != 0 {
            return Err("GGUF first tensor does not start at data offset zero".into());
        }
        for (at, &index) in positions.iter().enumerate() {
            let tensor = &tensor_index[index];
            let (block_elements, block_bytes) = block_geometry(tensor.kind)
                .ok_or_else(|| format!("unsupported GGUF tensor type {}", tensor.kind))?;
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |product, dim| product.checked_mul(*dim))
                .ok_or("GGUF tensor element count overflow")?;
            if tensor.dimensions[0] % block_elements != 0 {
                return Err(format!("{}: tensor row is not block aligned", tensor.name).into());
            }
            let bytes = elements
                .checked_div(block_elements)
                .and_then(|blocks| blocks.checked_mul(block_bytes))
                .ok_or("GGUF tensor byte count overflow")?;
            let end = tensor
                .offset
                .checked_add(bytes)
                .ok_or("GGUF tensor end overflow")?;
            let next = positions
                .get(at + 1)
                .map(|&next| tensor_index[next].offset)
                .unwrap_or(size - data_start);
            if end > next || next - end >= alignment {
                return Err(format!(
                    "{}: tensor bytes overlap or have an invalid gap",
                    tensor.name
                )
                .into());
            }
            tensor_index[index].bytes = bytes;
        }
    }
    if let (Some(no), Some(count)) = (split_no, split_count)
        && (count == 0 || no >= count)
    {
        return Err("invalid GGUF split metadata".into());
    }
    let summary = Summary {
        tensors,
        metadata,
        architecture,
        split_no,
        split_count,
        split_tensors_count,
        data_start,
        file_size: size,
        types,
    };
    Ok(TensorIndex {
        summary,
        tensors: tensor_index,
    })
}

#[cfg(test)]
#[path = "gguf_digest_capture_sdet.rs"]
mod tests;

// Additive opt-in opener only. Original open_expert_capture prepares old
// prezeroed banks; the whole SHA/index implementation above is shared unchanged.
pub(crate) fn open_incremental_expert_capture(
    path: &Path,
    expected_digest: &str,
    retained_kar: Option<&File>,
) -> Result<(VerifiedGgufFile, ProvisionalExpertSource)> {
    open_with_capture(path, expected_digest, |index| {
        ProvisionalExpertSource::prepare_incremental(index, retained_kar)
    })
}
