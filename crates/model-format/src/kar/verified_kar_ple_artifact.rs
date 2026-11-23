//! VerifiedKarPleArtifact: an archive verified against its pins (full pass or sparse extents) that serves PLE row
//! reads (16-row, batched or via an owned reader) and exposes digests, extents and startup-read accounting.

use super::{
    ArchiveView, Extent, FanOut, File, KarError, KarImmutableSource, KarInspection, KarPlePartProvenance,
    KarPleProfile, KarPleRowPacket, KarPleRowReader, KarStartupRead, KarTensorSource, KarTrust, PLE_ROWS, ROW_HANDLES,
    VerifiedKarPleArtifact, VerifiedPart, digest_extents, extents, extents_bytes, extents_cover,
    identity_recheck_enabled, independent_handles, is_unlinked, normalize_extents, read_region, read_rows_parallel,
    typed, u16_at, u64_at,
};

mod verify;
use crate::verify_stamp::VerifyPolicy;
use verify::verify_archive;

impl VerifiedKarPleArtifact {
    pub fn verify(source: KarImmutableSource, profile: KarPleProfile) -> Result<Self, KarError> {
        Self::verify_with(source, profile, (None, &VerifyPolicy::default()))
    }
    /// [`Self::verify`], except that a stamp of `policy` for this very file in this very state, or the parent's
    /// attestation of an unlinked sealed memfd, stands in for the whole-archive SHA-256 and payload CRC pass.
    pub fn verify_under(
        source: KarImmutableSource,
        profile: KarPleProfile,
        policy: &VerifyPolicy,
    ) -> Result<Self, KarError> {
        Self::verify_with(source, profile, (None, policy))
    }
    /// `verify` for a sealed memfd that holds only the bytes the serve path reads (holes elsewhere, same file offsets
    /// and
    /// length): the full-archive SHA-256 and the payload CRCs cannot be computed, so the pinned `extents_sha256`
    /// ([`digest_extents_with`] over `serve_extents`, measured once from the archive that matched its full pin) stands
    /// in for them, and the directory digest in the header (checked by `inspect`, inside the extents) covers the rest.
    /// Fails closed: a wrong digest, a read range outside the extents or a changed length is an error.
    pub fn verify_sparse(
        source: KarImmutableSource,
        profile: KarPleProfile,
        extents_sha256: &[u8; 32],
    ) -> Result<Self, KarError> {
        Self::verify_with(source, profile, (Some(extents_sha256), &VerifyPolicy::default()))
    }
    /// `how`: the pinned digest of a sparse copy's extents (`None`: a whole archive) and what vouches for the file.
    pub(super) fn verify_with(
        source: KarImmutableSource,
        profile: KarPleProfile,
        how: (Option<&[u8; 32]>, &VerifyPolicy),
    ) -> Result<Self, KarError> {
        let (sparse_pin, policy) = how;
        let mut reader = source.inspection;
        let checked = verify_archive(&mut reader, &profile, (sparse_pin, policy))?;
        Ok(Self {
            reader,
            profile,
            parts: checked.parts,
            books: checked.books,
            handles: std::sync::OnceLock::new(),
            serve_extents: checked.serve_extents,
            sparse: sparse_pin.is_some(),
            startup: checked.startup,
            identity: checked.identity,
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
        // 16 rows are 48 random reads of a cold file: eight threads on handles of their own, two rows each. A file the
        // page cache
        // holds answers each read in about a microsecond, and eight thread starts and joins then cost more than the
        // reads
        // (about 0.1 ms per token of a decode window); `probes_warm_file` reads the first row on this thread, times
        // it, and reads the
        // other fifteen here too when it was served from memory.
        let fan_out = FanOut { max_threads: 8, min_rows_per_thread: 2, probes_warm_file: true };
        let packets = read_rows_parallel(self.archive_view(), rows, fan_out)?;
        let mut out = [KarPleRowPacket { payload: [0; 50], partition: 0 }; 16];
        out.copy_from_slice(&packets);
        Ok(out)
    }
    /// Handles with a file object of their own (so reads through two of them can be in flight at once).
    pub(super) fn row_handles(&self) -> &[File] {
        self.handles.get_or_init(|| independent_handles(&self.reader.file, ROW_HANDLES))
    }
    /// `read_rows` over any number of rows: the same three region reads per row, the same bounds and non-finite
    /// scale refusals, but positional (`pread`, no seek) and split over a few threads, because the batched prefill
    /// reads every row of a chunk the cache does not hold at once (tens of thousands on a cold chunk).
    pub fn read_rows_batch(&self, rows: &[u64]) -> Result<Vec<KarPleRowPacket>, KarError> {
        let fan_out = FanOut { max_threads: 32, min_rows_per_thread: 512, probes_warm_file: false };
        read_rows_parallel(self.archive_view(), rows, fan_out)
    }
    /// The archive as the row reads see it: the handles of its own (opened on first use) and the verified state.
    fn archive_view(&self) -> ArchiveView<'_> {
        ArchiveView {
            files: self.row_handles(),
            parts: &self.parts,
            archive_bytes: self.archive_bytes(),
            identity: self.identity.as_ref(),
        }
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
