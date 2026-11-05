//! Moved out of the parent module by STRA-338: impl VerifiedKarPleArtifact.

#[allow(unused_imports)]
use super::*;

impl VerifiedKarPleArtifact {
    pub fn verify(source: KarImmutableSource, profile: KarPleProfile) -> Result<Self, KarError> {
        Self::verify_with(source, profile, None)
    }
    /// `verify` for a sealed memfd that holds only the bytes the serve path reads (holes elsewhere, same file offsets and
    /// length): the full-archive SHA-256 and the payload CRCs cannot be computed, so the pinned `extents_sha256`
    /// ([`digest_extents_with`] over `serve_extents`, measured once from the archive that matched its full pin) stands
    /// in for them, and the directory digest in the header (checked by `inspect`, inside the extents) covers the rest.
    /// Fails closed: a wrong digest, a read range outside the extents or a changed length is an error.
    pub fn verify_sparse(source: KarImmutableSource, profile: KarPleProfile, extents_sha256: &[u8; 32]) -> Result<Self, KarError> {
        Self::verify_with(source, profile, Some(extents_sha256))
    }
    pub(super) fn verify_with(source: KarImmutableSource, profile: KarPleProfile, sparse_pin: Option<&[u8; 32]>) -> Result<Self, KarError> {
        let mut reader = source.inspection;
        if reader.file.metadata().map_err(KarError::Io)?.len() != profile.spec.archive_bytes
            || reader.summary.archive_bytes != profile.spec.archive_bytes
            || reader.summary.source_bytes != profile.spec.virtual_f32_bytes
            || reader.summary.source_digest != profile.spec.virtual_f32_sha256
        {
            return Err(KarError::Integrity(
                "KAR archive/provenance identity mismatch",
            ));
        }
        // A stamp for exactly this file in exactly this state (see verify_stamp.rs) stands in for the full
        // SHA-256 + CRC pass; a sealed memfd has no stable identity and always takes the full pass.
        let identity = reader
            .file
            .metadata()
            .ok()
            .and_then(|m| crate::verify_stamp::FileIdentity::of(&m));
        let stamps = crate::verify_stamp::global();
        // An unlinked sealed memfd: only if the parent attested the copy (see `set_attested_archive`).
        let attested_memfd = identity.is_none() && crate::verify_stamp::attested_archive() && is_unlinked(&reader.file);
        let stamped = matches!((stamps, identity.as_ref()), (Some(s), Some(id)) if s.trusts("kar", &profile.spec.archive_sha256, id));
        let trusted = attested_memfd || stamped;
        let trust = if sparse_pin.is_some() {
            KarTrust::SparseExtents
        } else if attested_memfd {
            KarTrust::AttestedMemfd
        } else if stamped {
            KarTrust::Stamp
        } else {
            KarTrust::FullPass
        };
        // A sparse copy never takes a stamp or an attestation: those speak for the whole archive, which it does not hold.
        if sparse_pin.is_none() && !trusted {
            reader.verify_integrity(profile.spec.archive_bytes, &profile.spec.archive_sha256)?;
            if let (Some(stamps), Some(before)) = (stamps, identity)
                && reader
                    .file
                    .metadata()
                    .ok()
                    .and_then(|m| crate::verify_stamp::FileIdentity::of(&m))
                    == Some(before)
            {
                let _ = stamps.record("kar", &profile.spec.archive_sha256, &before);
            }
        }
        let mut parts = Vec::new();
        let mut books = Vec::new();
        let mut book_at_list = Vec::new();
        parts
            .try_reserve_exact(profile.spec.parts.len())
            .map_err(|_| KarError::Allocation)?;
        books
            .try_reserve_exact(profile.spec.parts.len())
            .map_err(|_| KarError::Allocation)?;
        for p in &profile.spec.parts {
            let index = reader
                .sources
                .iter()
                .position(|s| s.name == p.name)
                .ok_or(KarError::Profile("KAR PLE partition missing"))?;
            let s = &reader.sources[index];
            let record = &reader.directory[index * 192..(index + 1) * 192];
            if s.dimensions != [160, p.row_count]
                || s.dtype != 0
                || s.storage_class != 0
                || record[45] != 0
                || u16_at(record, 46) != 32
                || s.planes_min > 2
                || s.planes_max < 2
                || s.digest != p.derived_f32_sha256
                || s.offset != p.derived_f32_offset
            {
                return Err(KarError::Profile(
                    "KAR PLE partition/source mapping mismatch",
                ));
            }
            let scales = u64_at(record, 64);
            let planes = s.planes_offset;
            let stride = u64::from(s.plane_stride_bytes);
            let book_at = u64_at(record, 80)
                .checked_add(4)
                .ok_or(KarError::Range("KAR PLE book overflow"))?;
            let bytes = read_region(&mut reader.file, book_at, 8).map_err(typed)?;
            let book = std::array::from_fn(|i| u16_at(&bytes, i * 2));
            if book.iter().any(|b| b & 0x7c00 == 0x7c00) {
                return Err(KarError::Profile("KAR PLE nonfinite book"));
            }
            parts.push(VerifiedPart {
                row_base: p.row_base,
                row_count: p.row_count,
                scales,
                planes,
                stride,
            });
            books.push(book);
            book_at_list.push(book_at);
        }
        let serve_extents = normalize_extents(
            &extents::exact_reads(reader.payload_offset, &parts, &book_at_list)?,
            profile.spec.archive_bytes,
        )?;
        if let Some(pin) = sparse_pin {
            // Every byte a row read can touch lies inside the extents (a row read is bounded by its partition), so no
            // read can land in a hole; then the bytes of the extents must be the pinned ones.
            for part in &parts {
                for read in part.reads()? {
                    if !extents_cover(&serve_extents, read.offset, read.len) {
                        return Err(KarError::Range("KAR PLE read outside the sparse extents"));
                    }
                }
            }
            let digest = digest_extents(&reader.file, &serve_extents, |_| {})?;
            if &digest != pin {
                return Err(KarError::Integrity("KAR sparse extents SHA-256 mismatch"));
            }
        }
        let after = reader.file.metadata().map_err(KarError::Io)?;
        if after.len() != profile.spec.archive_bytes {
            return Err(KarError::Integrity("KAR archive length changed"));
        }
        // An ordinary file must be in the very state that was verified (or stamped) at the start of this call.
        if identity.is_some() && crate::verify_stamp::FileIdentity::of(&after) != identity {
            return Err(KarError::Integrity("KAR archive file changed while it was verified"));
        }
        let startup = KarStartupRead {
            trust,
            metadata_bytes: reader.metadata_bytes,
            book_bytes: 8 * parts.len() as u64,
            hashed_bytes: if sparse_pin.is_some() {
                extents_bytes(&serve_extents)
            } else if trusted {
                0
            } else {
                profile.spec.archive_bytes
            },
        };
        Ok(Self {
            reader,
            profile,
            parts,
            books,
            handles: std::sync::OnceLock::new(),
            serve_extents,
            sparse: sparse_pin.is_some(),
            startup,
            identity: if identity_recheck_enabled() { identity } else { None },
        })
    }
    /// The ranges of the archive the serve path reads (page-aligned, sorted, merged).
    pub fn serve_extents(&self) -> &[Extent] {
        &self.serve_extents
    }
    /// Verified as a sparse copy (by the digest of its extents, not the whole archive).
    pub fn is_sparse(&self) -> bool {
        self.sparse
    }
    /// What opening this archive read from it, for the startup log (`KarStartupRead`).
    pub fn startup_read(&self) -> KarStartupRead {
        self.startup
    }
    /// True when row reads compare the open file with its verified state (an ordinary file, not a memfd).
    pub fn rechecks_file_identity(&self) -> bool {
        self.identity.is_some()
    }
    pub fn archive_sha256(&self) -> &[u8; 32] {
        &self.profile.spec.archive_sha256
    }
    pub fn archive_bytes(&self) -> u64 {
        self.profile.spec.archive_bytes
    }
    /// Digest of the trusted provenance manifest; never the archive/source digest.
    pub fn profile_sha256(&self) -> &[u8; 32] {
        &self.profile.spec.provenance_sha256
    }
    pub fn native_shard_sha256(&self) -> &[[u8; 32]; 2] {
        &self.profile.spec.native_shard_sha256
    }
    pub fn row_count(&self) -> u64 {
        PLE_ROWS
    }
    pub fn partition_books(&self) -> &[[u16; 4]] {
        &self.books
    }
    pub fn read_rows(&mut self, rows: &[u64; 16]) -> Result<[KarPleRowPacket; 16], KarError> {
        if rows.iter().any(|r| *r >= PLE_ROWS) {
            return Err(KarError::Range("KAR PLE row outside table"));
        }
        // 16 rows are 48 random reads of a cold file: eight threads on handles of their own, two rows each. A file the page cache
        // holds answers each read in about a microsecond, and eight thread starts and joins then cost more than the reads
        // (about 0.1 ms per token of a decode window); `warm_probe` reads the first row on this thread, times it, and reads the
        // other fifteen here too when it was served from memory.
        let packets = read_rows_parallel(self.row_handles(), &self.parts, self.archive_bytes(), self.identity.as_ref(), rows, 8, 2, true)?;
        let mut out = [KarPleRowPacket {
            payload: [0; 50],
            partition: 0,
        }; 16];
        out.copy_from_slice(&packets);
        Ok(out)
    }
    /// Handles with a file object of their own (so reads through two of them can be in flight at once).
    pub(super) fn row_handles(&self) -> &[File] {
        self.handles
            .get_or_init(|| independent_handles(&self.reader.file, ROW_HANDLES))
    }
    /// `read_rows` over any number of rows: the same three region reads per row, the same bounds and non-finite
    /// scale refusals, but positional (`pread`, no seek) and split over a few threads, because the batched prefill
    /// reads every row of a chunk the cache does not hold at once (tens of thousands on a cold chunk).
    pub fn read_rows_batch(&self, rows: &[u64]) -> Result<Vec<KarPleRowPacket>, KarError> {
        read_rows_parallel(self.row_handles(), &self.parts, self.archive_bytes(), self.identity.as_ref(), rows, 32, 512, false)
    }
    /// An owned reader of the same rows (handles of its own and a copy of the partition table) that another thread
    /// can use while this artifact is busy: the prefill reads the rows of the next chunk ahead.
    pub fn row_reader(&self) -> Result<KarPleRowReader, KarError> {
        Ok(KarPleRowReader {
            files: independent_handles(&self.reader.file, ROW_HANDLES),
            parts: self.parts.clone(),
            archive_bytes: self.archive_bytes(),
            identity: self.identity,
        })
    }
}
