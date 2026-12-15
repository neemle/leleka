//! File readers of the MTP runtime pack: dense.txt index, dense blob, experts.bin chunk streaming with the Inf/NaN
//! scale scan, and the draft vocabulary selection. Each mirrors the Original mtp.cpp read semantics and size limits.

use super::{
    DENSE_LIMIT, DRAFT_VOCAB_MAX_IDS, DenseIndex, DraftVocab, INDEX_LIMIT, Path, PathBuf, Read, RtError, RtResult,
    StreamError, dv, open_regular, zeroed,
};

pub(crate) fn read_index(directory: &Path) -> RtResult<DenseIndex> {
    let open = || RtError::CannotOpenIndex { directory: directory.display().to_string() };
    let file = open_regular(&directory.join("dense.txt")).ok_or_else(open)?;
    if file.metadata().map_err(|_| open())?.len() > INDEX_LIMIT {
        return Err(RtError::IndexTooLarge);
    }
    let mut bytes = Vec::new();
    file.take(INDEX_LIMIT + 1).read_to_end(&mut bytes).map_err(|_| open())?;
    if bytes.len() as u64 > INDEX_LIMIT {
        return Err(RtError::IndexTooLarge);
    }
    DenseIndex::parse(std::str::from_utf8(&bytes).map_err(|_| RtError::IndexNotAscii)?)
}

/// Whole-file read (`read_file` of mtp.cpp:76-91): one allocation of the file
/// length and one read. Length comes from file metadata (64-bit, as the
/// seek/tell pair of the Original) and is bounded by `DENSE_LIMIT`.
pub(crate) fn read_dense(directory: &Path) -> RtResult<Vec<u8>> {
    let file = open_regular(&directory.join("dense.bin")).ok_or(RtError::CannotReadDense)?;
    let length = file.metadata().map_err(|_| RtError::CannotReadDense)?.len();
    if length > DENSE_LIMIT {
        return Err(RtError::DenseTooLarge);
    }
    let mut blob = zeroed(usize::try_from(length).map_err(|_| RtError::DenseTooLarge)?)?;
    let mut file = file;
    file.read_exact(&mut blob).map_err(|_| RtError::CannotReadDense)?;
    Ok(blob)
}

/// `n_expert * BLOB` with checked arithmetic.
pub(crate) fn expert_bank_bytes(n_expert: u64, blob: u64) -> RtResult<u64> {
    n_expert.checked_mul(blob).ok_or(RtError::ExpertSizeOverflow)
}

/// The absolute scale-half ranges of experts.bin inside `[offset, offset+len)`
/// must not hold an Inf/NaN f16. Offsets and lengths must be even.
pub(crate) fn expert_scales_finite(offset: u64, chunk: &[u8], blob: u64) -> bool {
    // A blob holds 16 code bytes and 2 scale bytes per Q2_0 block, every code plane before every scale plane.
    let scales_at = blob / 18 * 16;
    if blob == 0 || !blob.is_multiple_of(18) || !offset.is_multiple_of(2) || !chunk.len().is_multiple_of(2) {
        return false;
    }
    let end = offset + chunk.len() as u64;
    let mut at = offset;
    while at < end {
        let within = at % blob;
        if within < scales_at {
            at += scales_at - within;
            continue;
        }
        let stop = (at - within + blob).min(end);
        let from = (at - offset) as usize;
        let to = (stop - offset) as usize;
        if chunk[from..to].as_chunks::<2>().0.iter().any(|h| u16::from_le_bytes([h[0], h[1]]) & 0x7c00 == 0x7c00) {
            return false;
        }
        at = stop;
    }
    true
}

/// `experts.bin` chunk loop of mtp.cpp:171-184. Open first, let the caller
/// allocate (`before_read`), then read `bytes` in `chunk_bytes` pieces, each
/// handed to `sink(offset, data)`; trailing file bytes are ignored. The chunk
/// vector is allocated in full even when `bytes` is smaller, as in Original.
pub(crate) fn stream_experts<E>(
    directory: &Path,
    bytes: u64,
    chunk_bytes: usize,
    before_read: impl FnOnce() -> std::result::Result<(), E>,
    mut sink: impl FnMut(u64, &[u8]) -> std::result::Result<(), E>,
) -> std::result::Result<(), StreamError<E>> {
    let mut file = open_regular(&directory.join("experts.bin")).ok_or(StreamError::Rt(RtError::CannotOpenExperts))?;
    before_read().map_err(StreamError::Sink)?;
    if chunk_bytes == 0 {
        return Err(StreamError::Rt(RtError::Host));
    }
    let mut chunk = zeroed(chunk_bytes).map_err(StreamError::Rt)?;
    let mut offset = 0u64;
    while offset < bytes {
        let n = (chunk.len() as u64).min(bytes - offset);
        let piece = &mut chunk[..n as usize];
        file.read_exact(piece).map_err(|_| StreamError::Rt(RtError::ExpertsTruncated))?;
        sink(offset, piece).map_err(StreamError::Sink)?;
        offset += n;
    }
    Ok(())
}

pub(crate) fn draft_vocab_path(directory: &Path) -> PathBuf {
    directory.join("draft_vocab.bin")
}

/// `bind_bytes` probe (mtp.cpp:259-266): `fopen` succeeded -> `ftell` size. Follows `LELEKA_DRAFT_VOCAB` (opt-in, see
/// `original_mtp_draft_vocab`); a refused selection reports no size here and fails in [`read_draft_vocab`].
pub(crate) fn observed_draft_vocab_bytes(directory: &Path) -> Option<u64> {
    observed_draft_vocab_bytes_with(directory, &dv::Setting::from_environment())
}

pub(crate) fn observed_draft_vocab_bytes_with(directory: &Path, setting: &dv::Setting) -> Option<u64> {
    match setting {
        dv::Setting::Default => observed_default_bytes(directory),
        _ => dv::probe_bytes(directory, &dv::select(directory, setting).ok()?),
    }
}

pub(super) fn observed_default_bytes(directory: &Path) -> Option<u64> {
    Some(open_regular(&draft_vocab_path(directory))?.metadata().ok()?.len())
}

/// `bind` reads `draft_vocab.bin` (mtp.cpp:393-396). Original ignores a file
/// that is unreadable or malformed in size; a valid-size file is a subset.
/// `LELEKA_DRAFT_VOCAB` (opt-in) replaces that file by a checked upstream subset; one log line says which.
pub(crate) fn read_draft_vocab(directory: &Path) -> RtResult<DraftVocab> {
    let selection = dv::select(directory, &dv::Setting::from_environment())?;
    if let Some(line) = dv::describe(&selection) {
        eprintln!("{line}");
    }
    read_selected_draft_vocab(directory, &selection)
}

#[cfg(test)]
pub(crate) fn read_draft_vocab_with(directory: &Path, setting: &dv::Setting) -> RtResult<DraftVocab> {
    read_selected_draft_vocab(directory, &dv::select(directory, setting)?)
}

pub(crate) fn read_selected_draft_vocab(directory: &Path, selection: &dv::Selection) -> RtResult<DraftVocab> {
    if let Some(subset) = dv::subset(selection) {
        return Ok(subset);
    }
    read_default_draft_vocab(directory)
}

pub(super) fn read_default_draft_vocab(directory: &Path) -> RtResult<DraftVocab> {
    let Some(mut file) = open_regular(&draft_vocab_path(directory)) else {
        return Ok(DraftVocab::Absent);
    };
    let Ok(length) = file.metadata().map(|m| m.len()) else {
        return Ok(DraftVocab::Absent);
    };
    if length < 4 || length % 4 != 0 {
        return Ok(DraftVocab::Absent);
    }
    if length / 4 > DRAFT_VOCAB_MAX_IDS {
        return Err(RtError::DraftVocabTooLarge);
    }
    let mut raw = zeroed(length as usize)?;
    if file.read_exact(&mut raw).is_err() {
        return Ok(DraftVocab::Absent);
    }
    Ok(DraftVocab::Subset(dv::ids_of(&raw)))
}

/// Every id must name a vocabulary row before the device gather reads it.
pub(crate) fn validate_subset(ids: &[i32], vocabulary: usize) -> RtResult<()> {
    if ids.is_empty() || vocabulary == 0 || ids.iter().any(|&id| id < 0 || id as usize >= vocabulary) {
        return Err(RtError::DraftVocabOutOfRange);
    }
    Ok(())
}
