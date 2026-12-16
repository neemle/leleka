//! The pinned KAR PLE profile: the conversion receipts it expects, the partition of the rows, and the verification of
//! the archive against them. Linux freezes a private inode before inspection; other platforms refuse the path form.

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
use super::private_copy;
use leleka_model_format::verify_stamp::VerifyPolicy;

use super::{
    ARCHIVE_DIGEST, File, InheritedKarArchive, InputBindingError, InputResult, KarPlePartProvenance, KarPleProfile,
    KarPleProfileSpec, LoadPhase, NATIVE_DIGESTS, PART0_F32_DIGEST, PART1_F32_DIGEST, PROVENANCE_DIGEST, Path,
    VIRTUAL_F32_DIGEST, VerifiedKarPleArtifact, error, input_failure, kar_failure,
};

/// Candidate expectations from independently verified v4 conversion receipts
/// d51353be and 0d8a4a52. Construction reads no archive and grants no serving
/// capability: retained immutable-source verification remains mandatory.
pub(crate) fn pinned_profile() -> InputResult<KarPleProfile> {
    KarPleProfile::new(pinned_profile_spec()?).map_err(error)
}

pub(super) fn pinned_parts() -> InputResult<Vec<KarPlePartProvenance>> {
    let mut parts = Vec::new();
    parts.try_reserve_exact(2).map_err(|_| InputBindingError::Allocation)?;
    parts.push(KarPlePartProvenance {
        name: "per_layer_token_embd.weight#leleka-part-001-of-002".into(),
        row_base: 0,
        row_count: 200_000_000,
        derived_f32_offset: 502_974_615_040,
        derived_f32_sha256: PART0_F32_DIGEST,
    });
    parts.push(KarPlePartProvenance {
        name: "per_layer_token_embd.weight#leleka-part-002-of-002".into(),
        row_base: 200_000_000,
        row_count: 120_001_536,
        derived_f32_offset: 630_974_615_040,
        derived_f32_sha256: PART1_F32_DIGEST,
    });
    Ok(parts)
}

pub(super) fn pinned_profile_spec() -> InputResult<KarPleProfileSpec> {
    Ok(KarPleProfileSpec {
        archive_bytes: 55_295_529_472,
        archive_sha256: ARCHIVE_DIGEST,
        provenance_sha256: PROVENANCE_DIGEST,
        virtual_f32_bytes: 707_775_598_080,
        virtual_f32_sha256: VIRTUAL_F32_DIGEST,
        native_shard_sha256: NATIVE_DIGESTS,
        parts: pinned_parts()?,
    })
}

/// Freeze a fresh private inode before inspection; never admit the shared source
/// inode as owner-controlled. Only the Linux provisioning path is supported.
#[cfg(target_os = "linux")]
pub(crate) fn load_pinned_archive(
    source: &Path,
    owner_root: &Path,
    verify: &VerifyPolicy,
) -> InputResult<VerifiedKarPleArtifact> {
    let profile = pinned_profile().map_err(|e| input_failure(LoadPhase::Profile, e))?;
    let mut source_file =
        private_copy::open_regular(source, Some(55_295_529_472)).map_err(|e| input_failure(LoadPhase::Source, e))?;
    verify_pinned_provenance(source).map_err(|e| input_failure(LoadPhase::Provenance, e))?;
    let reader = private_copy::freeze(&mut source_file, owner_root, 55_295_529_472)
        .map_err(|e| input_failure(LoadPhase::Freeze, e))?;
    let inspection =
        leleka_model_format::kar::KarInspection::inspect(reader).map_err(|e| kar_failure(LoadPhase::Inspect, e))?;
    // freeze() returns an owner-controlled immutable snapshot: Linux verifies
    // irrevocable seals; the macOS test path closes its writer and detaches names.
    VerifiedKarPleArtifact::verify_under(inspection.into_owner_controlled(), profile, verify)
        .map_err(|e| kar_failure(LoadPhase::Verify, e))
}

#[cfg(target_os = "linux")]
pub(super) fn verify_pinned_provenance(source: &Path) -> InputResult<()> {
    use sha2::Digest;
    let mut name = source.as_os_str().to_os_string();
    name.push(".provenance.json");
    let mut file = private_copy::open_regular(Path::new(&name), None)?;
    let length = file.metadata().map_err(private_copy::provenance_error)?.len();
    if length == 0 || length > 1024 * 1024 {
        return Err(InputBindingError::Range);
    }
    let (digest, total) = hash_stream(&mut file, length)?;
    if total != length || digest.finalize().as_slice() != PROVENANCE_DIGEST {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}

/// SHA-256 state and byte count of the file's stream, refused when it holds more than `length` bytes.
#[cfg(target_os = "linux")]
fn hash_stream(file: &mut File, length: u64) -> InputResult<(sha2::Sha256, u64)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let count = file.read(&mut buffer).map_err(private_copy::provenance_error)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > length {
            return Err(InputBindingError::Range);
        }
        digest.update(&buffer[..count]);
    }
    Ok((digest, total))
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn load_pinned_archive(
    _source: &Path,
    _owner_root: &Path,
    _verify: &VerifyPolicy,
) -> InputResult<VerifiedKarPleArtifact> {
    Err(InputBindingError::UnsupportedKind)
}

impl InheritedKarArchive {
    /// Crate-private metadata observation for provisional digest-stream capture.
    /// This is the actual retained immutable operator archive, not a producer
    /// certificate; full KAR hash/provenance admission still runs at binding.
    pub(crate) fn expert_capture_observation(&self) -> &File {
        &self.archive
    }
}
