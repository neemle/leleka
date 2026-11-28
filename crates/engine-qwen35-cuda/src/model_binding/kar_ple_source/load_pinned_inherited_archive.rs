//! Loads the verified PLE artifact from the inherited archive: the read handle, the startup log line of what was read,
//! and the row packets and readers the PLE cache takes its rows from. Windows keeps only the file-backed form.

#[cfg(target_os = "windows")]
use super::win_archive;
use leleka_model_format::verify_stamp::VerifyPolicy;

use super::{
    BindingIdentity, File, InheritedKarArchive, InputBindingError, InputResult, KarError, KarPleBinding, KarRowPacket,
    KarRowReader, LoadPhase, NATIVE_DIGESTS, PINNED_ARCHIVE_BYTES, PLE_ROWS, PROVENANCE_DIGEST, RefCell,
    VerifiedKarPleArtifact, pinned_profile,
};
#[cfg(target_os = "linux")]
use super::{open_sealed_archive_fd, reopen_read_only_archive, verify_open_provenance};

/// The read handle of the inherited archive: a read-only reopen of the file, or the sealed memfd itself.
#[cfg(target_os = "linux")]
fn open_archive_reader(source: &InheritedKarArchive) -> InputResult<File> {
    use std::os::fd::AsRawFd;
    if source.file_backed {
        reopen_read_only_archive(&source.archive, PINNED_ARCHIVE_BYTES).map_err(|e| input_failure(LoadPhase::Source, e))
    } else {
        let fd = u32::try_from(source.archive.as_raw_fd()).map_err(|_| InputBindingError::Range)?;
        open_sealed_archive_fd(fd, PINNED_ARCHIVE_BYTES).map_err(|e| input_failure(LoadPhase::Source, e))
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn load_pinned_inherited_archive(
    source: &InheritedKarArchive,
    verify: &VerifyPolicy,
) -> InputResult<VerifiedKarPleArtifact> {
    let profile = pinned_profile().map_err(|e| input_failure(LoadPhase::Profile, e))?;
    let reader = open_archive_reader(source)?;
    verify_open_provenance(&source.provenance, PROVENANCE_DIGEST)
        .map_err(|e| input_failure(LoadPhase::Provenance, e))?;
    let inspection =
        leleka_model_format::kar::KarInspection::inspect(reader).map_err(|e| kar_failure(LoadPhase::Inspect, e))?;
    // Only an independently owned, detached, fully sealed inode reaches this boundary.
    let Some(sparse) = source.sparse.as_ref() else {
        let artifact = VerifiedKarPleArtifact::verify_under(inspection.into_owner_controlled(), profile, verify)
            .map_err(|e| kar_failure(LoadPhase::Verify, e))?;
        log_startup_read(source, &artifact);
        return Ok(artifact);
    };
    // A sparse memfd: the digest of its extents, not the archive's SHA-256. The extents the governor locks must be
    // exactly the ones the verifier hashed and the row reader reads.
    let artifact =
        VerifiedKarPleArtifact::verify_sparse(inspection.into_owner_controlled(), profile, &sparse.extents_sha256)
            .map_err(|e| kar_failure(LoadPhase::Verify, e))?;
    if artifact.serve_extents() != sparse.extents.as_slice() {
        return Err(input_failure(LoadPhase::Verify, InputBindingError::Metadata));
    }
    log_startup_read(source, &artifact);
    Ok(artifact)
}

/// One line in the engine log of what opening the archive read from it: the header, directory and books, and whether
/// the whole archive was hashed (a stamp or the parent's attestation makes that 0). The rows a request reads later are
/// not in it; they pass through the page cache of an ordinary file one 4 KiB page at a time.
pub(super) fn log_startup_read(source: &InheritedKarArchive, artifact: &VerifiedKarPleArtifact) {
    let read = artifact.startup_read();
    eprintln!(
        "leleka-kar-startup source={} verify={} metadata_bytes={} book_bytes={} hashed_bytes={} \
         total_read_bytes={} identity_recheck={}",
        if source.file_backed { "file" } else { "memfd" },
        read.trust.as_str(),
        read.metadata_bytes,
        read.book_bytes,
        read.hashed_bytes,
        read.total_bytes(),
        artifact.rechecks_file_identity()
    );
}

/// Windows: only the file-backed form exists (`open_read_only_file`); the archive is shared read-only while open.
#[cfg(target_os = "windows")]
pub(crate) fn load_pinned_inherited_archive(
    source: &InheritedKarArchive,
    verify: &VerifyPolicy,
) -> InputResult<VerifiedKarPleArtifact> {
    let profile = pinned_profile().map_err(|e| input_failure(LoadPhase::Profile, e))?;
    if !source.file_backed {
        return Err(input_failure(LoadPhase::Source, InputBindingError::UnsupportedKind));
    }
    let reader = win_archive::reopen_read_only_archive(&source.archive, PINNED_ARCHIVE_BYTES)
        .map_err(|e| input_failure(LoadPhase::Source, e))?;
    win_archive::verify_open_provenance(&source.provenance, PROVENANCE_DIGEST)
        .map_err(|e| input_failure(LoadPhase::Provenance, e))?;
    let inspection =
        leleka_model_format::kar::KarInspection::inspect(reader).map_err(|e| kar_failure(LoadPhase::Inspect, e))?;
    let artifact = VerifiedKarPleArtifact::verify_under(inspection.into_owner_controlled(), profile, verify)
        .map_err(|e| kar_failure(LoadPhase::Verify, e))?;
    log_startup_read(source, &artifact);
    Ok(artifact)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(crate) fn load_pinned_inherited_archive(
    _source: &InheritedKarArchive,
    _verify: &VerifyPolicy,
) -> InputResult<VerifiedKarPleArtifact> {
    Err(InputBindingError::UnsupportedKind)
}
impl KarRowPacket {
    pub(crate) fn payload(&self) -> &[u8; 50] {
        &self.payload
    }
    pub(crate) fn partition(&self) -> u16 {
        self.partition
    }
}
impl KarRowReader {
    pub(crate) fn read_rows(&self, rows: &[u64], max_threads: usize) -> InputResult<Vec<KarRowPacket>> {
        let packets = self.reader.read_rows(rows, max_threads).map_err(error)?;
        Ok(packets.into_iter().map(|p| KarRowPacket { payload: *p.payload(), partition: p.partition() }).collect())
    }
}
impl KarPleBinding {
    pub(crate) fn new(
        identity: &BindingIdentity,
        archive: VerifiedKarPleArtifact,
        settings: std::sync::Arc<crate::settings::Settings>,
    ) -> InputResult<Self> {
        // These are the same immutable source pins as Qwen4ExpArtifact. A label is insufficient.
        const NATIVE: [[u8; 32]; 2] = NATIVE_DIGESTS;
        if archive.row_count() != PLE_ROWS || archive.native_shard_sha256() != &NATIVE {
            return Err(InputBindingError::Metadata);
        }
        let mut books = Vec::new();
        books.try_reserve_exact(archive.partition_books().len()).map_err(|_| InputBindingError::Allocation)?;
        books.extend_from_slice(archive.partition_books());
        if books.is_empty() || books.len() > 65535 {
            return Err(InputBindingError::Geometry);
        }
        Ok(Self {
            identity: identity.clone(),
            archive_digest: *archive.archive_sha256(),
            profile_digest: *archive.profile_sha256(),
            books: books.into_boxed_slice(),
            archive: RefCell::new(archive),
            settings,
        })
    }
    pub(crate) fn settings(&self) -> &crate::settings::Settings {
        &self.settings
    }
    pub(crate) fn identity(&self) -> BindingIdentity {
        self.identity.clone()
    }
    pub(crate) fn matches(&self, identity: &BindingIdentity) -> bool {
        self.identity.matches(identity)
    }
    pub(crate) fn archive_digest(&self) -> &[u8; 32] {
        &self.archive_digest
    }
    pub(crate) fn profile_digest(&self) -> &[u8; 32] {
        &self.profile_digest
    }
    pub(crate) fn books(&self) -> &[[u16; 4]] {
        &self.books
    }
    pub(crate) fn read_rows(&self, rows: &[u64; 16]) -> InputResult<[KarRowPacket; 16]> {
        let packets =
            self.archive.try_borrow_mut().map_err(|_| InputBindingError::Busy)?.read_rows(rows).map_err(error)?;
        Ok(packets.map(|p| KarRowPacket { payload: *p.payload(), partition: p.partition() }))
    }
    /// An owned reader of the same rows for another thread (the prefill's read-ahead of the next chunk's rows).
    pub(crate) fn row_reader(&self) -> InputResult<KarRowReader> {
        let reader = self.archive.try_borrow().map_err(|_| InputBindingError::Busy)?.row_reader().map_err(error)?;
        Ok(KarRowReader { reader })
    }
    /// `read_rows` for any number of rows (the batched prefill's cache misses).
    pub(crate) fn read_rows_batch(&self, rows: &[u64]) -> InputResult<Vec<KarRowPacket>> {
        let packets =
            self.archive.try_borrow().map_err(|_| InputBindingError::Busy)?.read_rows_batch(rows).map_err(error)?;
        Ok(packets.into_iter().map(|p| KarRowPacket { payload: *p.payload(), partition: p.partition() }).collect())
    }
}
pub(super) fn error(error: KarError) -> InputBindingError {
    match error {
        KarError::Allocation => InputBindingError::Allocation,
        KarError::Io(_) => InputBindingError::Read,
        KarError::Range(_) => InputBindingError::Range,
        KarError::Format(_) | KarError::Integrity(_) | KarError::Profile(_) => InputBindingError::Metadata,
    }
}

// Every label comes from a closed source-defined class. Neither error Display
// nor error-supplied text is included; diagnostics never alter the typed error.
pub(super) fn input_diagnostic<W: std::io::Write>(
    sink: &mut W,
    phase: LoadPhase,
    error: InputBindingError,
) -> InputBindingError {
    let _ = writeln!(sink, "leleka-kar phase={phase:?} class={error:?}");
    error
}
pub(super) fn input_failure(phase: LoadPhase, error: InputBindingError) -> InputBindingError {
    input_diagnostic(&mut std::io::stderr().lock(), phase, error)
}
/// The stable class name a failure is logged under.
fn kar_class(failure: &KarError) -> &'static str {
    match failure {
        KarError::Allocation => "Allocation",
        KarError::Io(_) => "Io",
        KarError::Range(_) => "Range",
        KarError::Format("KAR header CRC-32 mismatch") => "HeaderCrc",
        KarError::Format(_) => "Format",
        KarError::Integrity(message) => integrity_class(message),
        KarError::Profile("KAR PLE partition missing") => "PartitionMissing",
        KarError::Profile("KAR PLE partition/source mapping mismatch") => "PartitionMapping",
        KarError::Profile("KAR PLE nonfinite book") => "BookFinite",
        KarError::Profile(_) => "Profile",
    }
}
fn integrity_class(message: &str) -> &'static str {
    match message {
        "KAR archive/provenance identity mismatch" => "ArchiveIdentity",
        "KAR full archive SHA-256 mismatch" => "ArchiveSha",
        "KAR payload CRC-32 mismatch" => "PayloadCrc",
        "KAR archive length changed" => "ArchiveLength",
        "KAR sparse extents SHA-256 mismatch" => "ExtentsSha",
        _ => "Integrity",
    }
}
pub(super) fn kar_diagnostic<W: std::io::Write>(sink: &mut W, phase: LoadPhase, failure: &KarError) {
    let class = kar_class(failure);
    if let KarError::Io(cause) = failure {
        let _ = writeln!(
            sink,
            "leleka-kar phase={phase:?} class={class} kind={:?} errno={:?}",
            cause.kind(),
            cause.raw_os_error()
        );
    } else {
        let _ = writeln!(sink, "leleka-kar phase={phase:?} class={class}");
    }
}
pub(super) fn kar_failure(phase: LoadPhase, failure: KarError) -> InputBindingError {
    kar_diagnostic(&mut std::io::stderr().lock(), phase, &failure);
    error(failure)
}
