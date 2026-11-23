//! The checks `VerifiedKarPleArtifact::verify_with` runs on an inspected archive.

use super::{
    Extent, File, KarError, KarInspection, KarPlePartProvenance, KarPleProfile, KarStartupRead, KarTensorSource,
    KarTrust, VerifiedPart, digest_extents, extents, extents_bytes, extents_cover, identity_recheck_enabled,
    is_unlinked, normalize_extents, read_region, typed, u16_at, u64_at,
};

type FileIdentity = crate::verify_stamp::FileIdentity;
type VerifyPolicy = crate::verify_stamp::VerifyPolicy;

/// What a successful verification leaves behind.
pub(super) struct Checked {
    pub(super) parts: Vec<VerifiedPart>,
    pub(super) books: Vec<[u16; 4]>,
    pub(super) serve_extents: Vec<Extent>,
    pub(super) startup: KarStartupRead,
    pub(super) identity: Option<FileIdentity>,
}

/// How the archive is vouched for: a stamp for this very file, or the parent's attestation of a memfd.
struct Admission<'p> {
    identity: Option<FileIdentity>,
    stamps: Option<&'p crate::verify_stamp::VerifyStamps>,
    attested_memfd: bool,
    stamped: bool,
}

fn current_identity(reader: &KarInspection) -> Option<FileIdentity> {
    reader.file.metadata().ok().and_then(|m| FileIdentity::of(&m))
}

impl<'p> Admission<'p> {
    fn decide(reader: &KarInspection, profile: &KarPleProfile, policy: &'p VerifyPolicy) -> Self {
        // A stamp for exactly this file in exactly this state (see verify_stamp.rs) stands in for the full
        // SHA-256 + CRC pass; a sealed memfd has no stable identity and always takes the full pass.
        let identity = current_identity(reader);
        let stamps = policy.stamps();
        // An unlinked sealed memfd: only if the parent attested the copy (see `VerifyPolicy::new`).
        let attested_memfd = identity.is_none() && policy.archive_attested() && is_unlinked(&reader.file);
        let stamped = match (stamps, identity.as_ref()) {
            (Some(s), Some(id)) => s.trusts("kar", &profile.spec.archive_sha256, id),
            _ => false,
        };
        Self { identity, stamps, attested_memfd, stamped }
    }

    fn trusted(&self) -> bool {
        self.attested_memfd || self.stamped
    }

    fn trust(&self, sparse: bool) -> KarTrust {
        if sparse {
            KarTrust::SparseExtents
        } else if self.attested_memfd {
            KarTrust::AttestedMemfd
        } else if self.stamped {
            KarTrust::Stamp
        } else {
            KarTrust::FullPass
        }
    }

    /// The whole-archive SHA-256 + CRC pass, unless a stamp or an attestation stands in for it.
    /// A sparse copy never takes a stamp or an attestation: those speak for the whole archive, which it does not hold.
    fn full_pass(&self, reader: &mut KarInspection, profile: &KarPleProfile, sparse: bool) -> Result<(), KarError> {
        if sparse || self.trusted() {
            return Ok(());
        }
        reader.verify_integrity(profile.spec.archive_bytes, &profile.spec.archive_sha256)?;
        if let (Some(stamps), Some(before)) = (self.stamps, self.identity)
            && current_identity(reader) == Some(before)
        {
            let _ = stamps.record("kar", &profile.spec.archive_sha256, &before);
        }
        Ok(())
    }

    fn hashed_bytes(&self, sparse: bool, serve_extents: &[Extent], archive_bytes: u64) -> u64 {
        if sparse {
            extents_bytes(serve_extents)
        } else if self.trusted() {
            0
        } else {
            archive_bytes
        }
    }
}

pub(super) fn verify_archive(
    reader: &mut KarInspection,
    profile: &KarPleProfile,
    (sparse_pin, policy): (Option<&[u8; 32]>, &VerifyPolicy),
) -> Result<Checked, KarError> {
    check_archive_identity(reader, profile)?;
    let admission = Admission::decide(reader, profile, policy);
    admission.full_pass(reader, profile, sparse_pin.is_some())?;
    let (parts, books, book_at_list) = verified_parts(reader, profile)?;
    let serve_extents = normalize_extents(
        &extents::exact_reads(reader.payload_offset, &parts, &book_at_list)?,
        profile.spec.archive_bytes,
    )?;
    if let Some(pin) = sparse_pin {
        check_sparse_extents(reader, &parts, &serve_extents, pin)?;
    }
    check_unchanged(reader, profile, admission.identity)?;
    let sparse = sparse_pin.is_some();
    let startup = KarStartupRead {
        trust: admission.trust(sparse),
        metadata_bytes: reader.metadata_bytes,
        book_bytes: 8 * parts.len() as u64,
        hashed_bytes: admission.hashed_bytes(sparse, &serve_extents, profile.spec.archive_bytes),
    };
    let identity = if identity_recheck_enabled() { admission.identity } else { None };
    Ok(Checked { parts, books, serve_extents, startup, identity })
}

fn check_archive_identity(reader: &KarInspection, profile: &KarPleProfile) -> Result<(), KarError> {
    if reader.file.metadata().map_err(KarError::Io)?.len() != profile.spec.archive_bytes
        || reader.summary.archive_bytes != profile.spec.archive_bytes
        || reader.summary.source_bytes != profile.spec.virtual_f32_bytes
        || reader.summary.source_digest != profile.spec.virtual_f32_sha256
    {
        return Err(KarError::Integrity("KAR archive/provenance identity mismatch"));
    }
    Ok(())
}

type Parts = (Vec<VerifiedPart>, Vec<[u16; 4]>, Vec<u64>);

/// The partitions of the profile, found in the archive: their tables, their books and where each book lies.
fn verified_parts(reader: &mut KarInspection, profile: &KarPleProfile) -> Result<Parts, KarError> {
    let mut parts = Vec::new();
    let mut books = Vec::new();
    let mut book_at_list = Vec::new();
    parts.try_reserve_exact(profile.spec.parts.len()).map_err(|_| KarError::Allocation)?;
    books.try_reserve_exact(profile.spec.parts.len()).map_err(|_| KarError::Allocation)?;
    for p in &profile.spec.parts {
        let (part, book, book_at) = verify_partition(reader, p)?;
        parts.push(part);
        books.push(book);
        book_at_list.push(book_at);
    }
    Ok((parts, books, book_at_list))
}

fn verify_partition(
    reader: &mut KarInspection,
    p: &KarPlePartProvenance,
) -> Result<(VerifiedPart, [u16; 4], u64), KarError> {
    let index =
        reader.sources.iter().position(|s| s.name == p.name).ok_or(KarError::Profile("KAR PLE partition missing"))?;
    let s = &reader.sources[index];
    let record = &reader.directory[index * 192..(index + 1) * 192];
    check_partition_mapping(s, record, p)?;
    let scales = u64_at(record, 64);
    let planes = s.planes_offset;
    let stride = u64::from(s.plane_stride_bytes);
    let book_at = u64_at(record, 80).checked_add(4).ok_or(KarError::Range("KAR PLE book overflow"))?;
    let book = read_book(&mut reader.file, book_at)?;
    let part = VerifiedPart { row_base: p.row_base, row_count: p.row_count, scales, planes, stride };
    Ok((part, book, book_at))
}

fn check_partition_mapping(s: &KarTensorSource, record: &[u8], p: &KarPlePartProvenance) -> Result<(), KarError> {
    let layout_ok = s.dtype == 0
        && s.storage_class == 0
        && record[45] == 0
        && u16_at(record, 46) == 32
        && s.planes_min <= 2
        && s.planes_max >= 2;
    let identity_ok =
        s.dimensions == [160, p.row_count] && s.digest == p.derived_f32_sha256 && s.offset == p.derived_f32_offset;
    if !layout_ok || !identity_ok {
        return Err(KarError::Profile("KAR PLE partition/source mapping mismatch"));
    }
    Ok(())
}

fn read_book(file: &mut File, book_at: u64) -> Result<[u16; 4], KarError> {
    let bytes = read_region(file, book_at, 8).map_err(typed)?;
    let book = std::array::from_fn(|i| u16_at(&bytes, i * 2));
    if book.iter().any(|b| b & 0x7c00 == 0x7c00) {
        return Err(KarError::Profile("KAR PLE nonfinite book"));
    }
    Ok(book)
}

/// Every byte a row read can touch lies inside the extents (a row read is bounded by its partition), so no
/// read can land in a hole; then the bytes of the extents must be the pinned ones.
fn check_sparse_extents(
    reader: &KarInspection,
    parts: &[VerifiedPart],
    serve_extents: &[Extent],
    pin: &[u8; 32],
) -> Result<(), KarError> {
    for part in parts {
        for read in part.reads()? {
            if !extents_cover(serve_extents, read.offset, read.len) {
                return Err(KarError::Range("KAR PLE read outside the sparse extents"));
            }
        }
    }
    let digest = digest_extents(&reader.file, serve_extents, |_| {})?;
    if &digest != pin {
        return Err(KarError::Integrity("KAR sparse extents SHA-256 mismatch"));
    }
    Ok(())
}

fn check_unchanged(
    reader: &KarInspection,
    profile: &KarPleProfile,
    identity: Option<FileIdentity>,
) -> Result<(), KarError> {
    let after = reader.file.metadata().map_err(KarError::Io)?;
    if after.len() != profile.spec.archive_bytes {
        return Err(KarError::Integrity("KAR archive length changed"));
    }
    // An ordinary file must be in the very state that was verified (or stamped) at the start of this call.
    if identity.is_some() && FileIdentity::of(&after) != identity {
        return Err(KarError::Integrity("KAR archive file changed while it was verified"));
    }
    Ok(())
}
