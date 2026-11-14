//! Opt-in transport only. The original digest/index gates still own admission.
use super::{
    BTreeMap, BufRead, BufReader, Cursor, Digest, Error, File, HashSet, IndexRules, Path, Read, ResidentTensor, Result,
    Seek, SeekFrom, Sha256, TensorIndex, VerifiedGgufFile, cursor, ensure_size, open_regular_file,
    parse_artifact_digest, parse_index, read_index_file, resident, stream_file_span,
};
use crate::qwen4exp::ProvisionalExpertSource;

pub(crate) fn open_expert_capture(
    path: &Path,
    expected_digest: &str,
    retained_kar: Option<&File>,
) -> Result<(VerifiedGgufFile, ProvisionalExpertSource)> {
    open_with_capture(path, expected_digest, |index| ProvisionalExpertSource::prepare(index, retained_kar))
}

fn open_with_capture(
    path: &Path,
    expected_digest: &str,
    prepare: impl FnOnce(&TensorIndex) -> ProvisionalExpertSource,
) -> Result<(VerifiedGgufFile, ProvisionalExpertSource)> {
    let expected_digest = parse_artifact_digest(expected_digest)?;
    let (mut file, metadata) = open_regular_file(path)?;
    let size = metadata.len();
    // Provisional parsing grants no source authority. Its failure is deferred,
    // and the original strict index is parsed independently AFTER full SHA.
    let mut capture = match read_provisional_index(&mut file, size, true) {
        Ok(index) => prepare(&index),
        Err(_) => ProvisionalExpertSource::geometry_failure(),
    };
    let actual_digest = digest_observed(&mut file, size, &mut capture)?;
    if actual_digest != expected_digest {
        return Err("GGUF artifact SHA256 mismatch".into());
    }
    ensure_size(&file, size, "GGUF source size changed during verification")?;
    let index = read_index_file(&mut file, size, true)?;
    ensure_size(&file, size, "GGUF source size changed during indexing")?;
    let mut verified = VerifiedGgufFile { file, index, artifact_sha256: actual_digest, resident_source_id: None };
    capture.bind_verified(&mut verified);
    Ok((verified, capture))
}

/// SHA-256 of the whole file, streamed once; the capture sees every chunk at its file position.
fn digest_observed(file: &mut File, size: u64, capture: &mut ProvisionalExpertSource) -> Result<[u8; 32]> {
    let mut digest = Sha256::new();
    let mut position = 0u64;
    stream_file_span(file, 0, size, |chunk| {
        digest.update(chunk);
        capture.observe(position, chunk);
        position += chunk.len() as u64; // bounded by the unchanged stream span
        Ok(())
    })?;
    Ok(digest.finalize().into())
}

// Bounded provisional header parse only; final authority remains the untouched
// strict parser after SHA. Large/malformed layouts only defer capture refusal.
fn read_provisional_index(file: &mut File, size: u64, strict: bool) -> Result<TensorIndex> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size.min(64 * 1024 * 1024));
    let rules = IndexRules {
        counts_ok: |tensors, metadata| tensors == 1223 && metadata <= 65_536,
        reject_wide_alignment: false,
    };
    parse_index(&mut cursor, size, strict, &rules)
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
    open_with_capture(path, expected_digest, |index| ProvisionalExpertSource::prepare_incremental(index, retained_kar))
}
