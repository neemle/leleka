//! Explicit, immutable experimental PLE source. This module never owns CUDA or sessions.
#![allow(dead_code)]
use super::qwen4exp_input::{BindingIdentity, InputBindingError, InputResult, PLE_ROWS};
use leleka_model_format::kar::{
    KarError, KarPlePartProvenance, KarPleProfile, KarPleProfileSpec, VerifiedKarPleArtifact,
};
use std::{
    cell::RefCell,
    fs::File,
    path::{Path, PathBuf},
};

pub(crate) const PINNED_ARCHIVE_BYTES: u64 = 55_295_529_472;

/// Operator-only ownership of an already irrevocably sealed KAR archive.
/// Construction is admission of the handles, not model or GPU verification.
pub struct InheritedKarArchive {
    archive: File,
    provenance: File,
    /// `open_read_only_file`: an ordinary read-only file instead of a sealed memfd (see there).
    file_backed: bool,
    /// `open_sparse`: the sealed memfd holds only the extents the serve path reads.
    sparse: Option<SparseArchive>,
}

/// A sealed memfd that holds only the byte ranges the serve path reads (`leleka_model_format::kar::Extent`); the rest is a hole.
struct SparseArchive {
    /// Pinned SHA-256 of the extents (`digest_extents_with`): what the verifier checks instead of the archive's SHA-256.
    extents_sha256: [u8; 32],
    /// The page-aligned extents, derived from the header and directory of the memfd (metadata reads only).
    extents: Vec<leleka_model_format::kar::Extent>,
}
impl InheritedKarArchive {
    #[cfg(target_os = "linux")]
    pub fn open(fd: u32, provenance: PathBuf) -> Result<Self, &'static str> {
        let archive = open_sealed_archive_fd(fd, PINNED_ARCHIVE_BYTES)
            .map_err(|_| "inherited KAR descriptor is not a pinned sealed archive")?;
        let provenance = private_copy::open_regular(&provenance, None)
            .map_err(|_| "inherited KAR provenance is not a regular file")?;
        verify_open_provenance(&provenance, PROVENANCE_DIGEST)
            .map_err(|_| "inherited KAR provenance verification failed")?;
        Ok(Self {
            archive,
            provenance,
            file_backed: false,
            sparse: None,
        })
    }

    /// `open` for a memfd that holds only the extents the serve path reads (`memfd_extents: ple_only`; **experimental**, off by
    /// default). Admission is the same (a sealed, unlinked memfd of the pinned length); what changes is the verification
    /// (`load_pinned_inherited_archive`): the digest of the extents stands in for the archive's SHA-256, and the memory governor
    /// locks and heals the extents only. `extents_sha256` comes from the supervisor (`--kar-sparse-extents-sha256`); when the
    /// binary carries a pinned digest the two must agree.
    #[cfg(target_os = "linux")]
    pub fn open_sparse(fd: u32, provenance: PathBuf, extents_sha256: [u8; 32]) -> Result<Self, &'static str> {
        let compiled = leleka_model_format::kar::PLE_EXTENTS_SHA256;
        if extents_sha256 == [0u8; 32] || (compiled != [0u8; 32] && compiled != extents_sha256) {
            return Err("sparse KAR extents digest is zero or differs from the pinned one");
        }
        let mut opened = Self::open(fd, provenance)?;
        let reader = open_sealed_archive_fd(fd, PINNED_ARCHIVE_BYTES)
            .map_err(|_| "inherited KAR descriptor is not a pinned sealed archive")?;
        let reads = leleka_model_format::kar::KarInspection::inspect(reader)
            .and_then(|inspection| inspection.serve_reads(&leleka_model_format::kar::PLE_PART_NAMES))
            .map_err(|_| "the header and directory of the sparse KAR memfd are not readable")?;
        opened.sparse = Some(SparseArchive { extents_sha256, extents: reads.extents });
        Ok(opened)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open_sparse(_fd: u32, _provenance: PathBuf, _extents_sha256: [u8; 32]) -> Result<Self, &'static str> {
        Err("a sparse sealed KAR archive requires Linux")
    }

    /// The `(offset, len)` ranges a sparse memfd holds, for the residency guard; `None` for a full archive.
    pub fn sparse_extents(&self) -> Option<Vec<(u64, u64)>> {
        self.sparse.as_ref().map(|s| s.extents.iter().map(|e| (e.offset, e.len)).collect())
    }

    /// The low-RAM form of the same pinned archive: the archive stays an ordinary file on the SSD and only the
    /// rows a request reads pass through the OS file cache, like the Original's `PleTable::open_kar` (ngram.cpp:
    /// `kar_open` with payload verification, then a read-only mapping of the file). A sealed memfd copy keeps
    /// all 55,295,529,472 bytes in shmem for the life of the process, which a 32-48 GB PC cannot hold.
    ///
    /// Weaker than the seal and therefore explicit: the full SHA-256 and every payload CRC are still verified at
    /// load (`load_pinned_inherited_archive`), but immutability afterwards rests on the operator: the file must
    /// be a regular file owned by this user with no write permission bits (`chmod a-w`) and a single link, and
    /// every later row read rechecks its length and inode.
    #[cfg(target_os = "linux")]
    pub fn open_read_only_file(archive: &Path, provenance: PathBuf) -> Result<Self, &'static str> {
        let archive = open_read_only_archive(archive, PINNED_ARCHIVE_BYTES)
            .map_err(|_| "KAR archive file is not the pinned read-only archive")?;
        let provenance = private_copy::open_regular(&provenance, None)
            .map_err(|_| "KAR provenance is not a regular file")?;
        verify_open_provenance(&provenance, PROVENANCE_DIGEST)
            .map_err(|_| "KAR provenance verification failed")?;
        Ok(Self {
            archive,
            provenance,
            file_backed: true,
            sparse: None,
        })
    }

    #[cfg(target_os = "windows")]
    pub fn open_read_only_file(archive: &Path, provenance: PathBuf) -> Result<Self, &'static str> {
        let archive = win_archive::open_read_only_archive(archive, PINNED_ARCHIVE_BYTES)
            .map_err(|_| "KAR archive file is not the pinned read-only archive")?;
        let provenance = win_archive::open_regular(&provenance)
            .map_err(|_| "KAR provenance is not a regular file")?;
        win_archive::verify_open_provenance(&provenance, PROVENANCE_DIGEST)
            .map_err(|_| "KAR provenance verification failed")?;
        Ok(Self {
            archive,
            provenance,
            file_backed: true,
            sparse: None,
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    pub fn open_read_only_file(_archive: &Path, _provenance: PathBuf) -> Result<Self, &'static str> {
        Err("KAR archive file requires Linux or Windows")
    }

    /// The admitted archive handle, for the memory governor's mapping (it is never read through it: the governor maps the
    /// descriptor only to lock it and to count its swapped pages).
    pub(crate) fn archive_handle(&self) -> &File {
        &self.archive
    }

    /// True for `open_read_only_file`.
    pub fn file_backed(&self) -> bool {
        self.file_backed
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open(_fd: u32, _provenance: PathBuf) -> Result<Self, &'static str> {
        Err("a sealed inherited KAR archive requires Linux; on Windows use --kar-archive-file")
    }
}

#[cfg(target_os = "linux")]
fn open_sealed_archive_fd(fd: u32, expected_bytes: u64) -> InputResult<File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    if !(3..=1_048_576).contains(&fd) || expected_bytes == 0 {
        return Err(InputBindingError::Range);
    }
    // Opening proc creates an independent file description, unlike dup/try_clone.
    // The retained owned handle remains valid after the supplied descriptor closes.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x800) // O_NONBLOCK: reject a pipe/FIFO without waiting for its peer.
        .open(format!("/proc/self/fd/{fd}"))
        .map_err(private_copy::provenance_error)?;
    let meta = file.metadata().map_err(private_copy::provenance_error)?;
    if !meta.is_file() || meta.len() != expected_bytes || meta.nlink() != 0 {
        return Err(InputBindingError::Range);
    }
    let required = rustix::fs::SealFlags::WRITE
        | rustix::fs::SealFlags::GROW
        | rustix::fs::SealFlags::SHRINK
        | rustix::fs::SealFlags::SEAL;
    if !rustix::fs::fcntl_get_seals(&file)
        .map_err(|_| InputBindingError::Read)?
        .contains(required)
    {
        return Err(InputBindingError::Metadata);
    }
    Ok(file)
}

/// An ordinary archive file for `InheritedKarArchive::open_read_only_file`: regular, the pinned length, one
/// link, owned by this user, no write permission bits for anyone.
#[cfg(target_os = "linux")]
fn open_read_only_archive(path: &Path, expected_bytes: u64) -> InputResult<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x800 | 0x20000) // O_NONBLOCK (reject FIFOs), O_NOFOLLOW
        .open(path)
        .map_err(private_copy::provenance_error)?;
    check_read_only_archive(&file, expected_bytes)?;
    Ok(file)
}

#[cfg(target_os = "linux")]
fn check_read_only_archive(file: &File, expected_bytes: u64) -> InputResult<()> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata().map_err(private_copy::provenance_error)?;
    if !meta.is_file() || meta.len() != expected_bytes || meta.nlink() != 1 {
        return Err(InputBindingError::Range);
    }
    // /proc/self is owned by this process's effective user
    let me = std::fs::metadata("/proc/self").map_err(private_copy::provenance_error)?.uid();
    if meta.mode() & 0o222 != 0 || meta.uid() != me {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}

/// An independent reader of the admitted read-only archive (same inode, rechecked).
#[cfg(target_os = "linux")]
fn reopen_read_only_archive(source: &File, expected_bytes: u64) -> InputResult<File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x800)
        .open(format!("/proc/self/fd/{}", source.as_raw_fd()))
        .map_err(private_copy::provenance_error)?;
    let (a, b) = (
        source.metadata().map_err(private_copy::provenance_error)?,
        file.metadata().map_err(private_copy::provenance_error)?,
    );
    if a.dev() != b.dev() || a.ino() != b.ino() {
        return Err(InputBindingError::Metadata);
    }
    check_read_only_archive(&file, expected_bytes)?;
    Ok(file)
}

#[cfg(target_os = "linux")]
fn verify_open_provenance(file: &File, expected_digest: [u8; 32]) -> InputResult<()> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::FileExt;
    let meta = file.metadata().map_err(private_copy::provenance_error)?;
    let length = meta.len();
    if !meta.is_file() || length == 0 || length > 1024 * 1024 {
        return Err(InputBindingError::Range);
    }
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut offset = 0u64;
    while offset < length {
        let count = usize::try_from((length - offset).min(buffer.len() as u64))
            .map_err(|_| InputBindingError::Range)?;
        file.read_exact_at(&mut buffer[..count], offset)
            .map_err(private_copy::provenance_error)?;
        digest.update(&buffer[..count]);
        offset += count as u64;
    }
    if file
        .metadata()
        .map_err(private_copy::provenance_error)?
        .len()
        != length
        || digest.finalize().as_slice() != expected_digest
    {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn load_pinned_inherited_archive(
    source: &InheritedKarArchive,
) -> InputResult<VerifiedKarPleArtifact> {
    use std::os::fd::AsRawFd;
    let profile = pinned_profile().map_err(|e| input_failure(LoadPhase::Profile, e))?;
    let reader = if source.file_backed {
        reopen_read_only_archive(&source.archive, PINNED_ARCHIVE_BYTES)
            .map_err(|e| input_failure(LoadPhase::Source, e))?
    } else {
        let fd = u32::try_from(source.archive.as_raw_fd()).map_err(|_| InputBindingError::Range)?;
        open_sealed_archive_fd(fd, PINNED_ARCHIVE_BYTES)
            .map_err(|e| input_failure(LoadPhase::Source, e))?
    };
    verify_open_provenance(&source.provenance, PROVENANCE_DIGEST)
        .map_err(|e| input_failure(LoadPhase::Provenance, e))?;
    let inspection = leleka_model_format::kar::KarInspection::inspect(reader)
        .map_err(|e| kar_failure(LoadPhase::Inspect, e))?;
    // Only an independently owned, detached, fully sealed inode reaches this boundary.
    let Some(sparse) = source.sparse.as_ref() else {
        let artifact = VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), profile)
            .map_err(|e| kar_failure(LoadPhase::Verify, e))?;
        log_startup_read(source, &artifact);
        return Ok(artifact);
    };
    // A sparse memfd: the digest of its extents, not the archive's SHA-256. The extents the governor locks must be exactly the
    // ones the verifier hashed and the row reader reads.
    let artifact = VerifiedKarPleArtifact::verify_sparse(inspection.into_owner_controlled(), profile, &sparse.extents_sha256)
        .map_err(|e| kar_failure(LoadPhase::Verify, e))?;
    if artifact.serve_extents() != sparse.extents.as_slice() {
        return Err(input_failure(LoadPhase::Verify, InputBindingError::Metadata));
    }
    log_startup_read(source, &artifact);
    Ok(artifact)
}

/// One line in the engine log of what opening the archive read from it: the header, directory and books, and whether the whole archive
/// was hashed (a stamp or the parent's attestation makes that 0). The rows a request reads later are not in it; they pass through the
/// page cache of an ordinary file one 4 KiB page at a time.
fn log_startup_read(source: &InheritedKarArchive, artifact: &VerifiedKarPleArtifact) {
    let read = artifact.startup_read();
    eprintln!(
        "leleka-kar-startup source={} verify={} metadata_bytes={} book_bytes={} hashed_bytes={} total_read_bytes={} identity_recheck={}",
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
) -> InputResult<VerifiedKarPleArtifact> {
    let profile = pinned_profile().map_err(|e| input_failure(LoadPhase::Profile, e))?;
    if !source.file_backed {
        return Err(input_failure(LoadPhase::Source, InputBindingError::UnsupportedKind));
    }
    let reader = win_archive::reopen_read_only_archive(&source.archive, PINNED_ARCHIVE_BYTES)
        .map_err(|e| input_failure(LoadPhase::Source, e))?;
    win_archive::verify_open_provenance(&source.provenance, PROVENANCE_DIGEST)
        .map_err(|e| input_failure(LoadPhase::Provenance, e))?;
    let inspection = leleka_model_format::kar::KarInspection::inspect(reader)
        .map_err(|e| kar_failure(LoadPhase::Inspect, e))?;
    let artifact = VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), profile)
        .map_err(|e| kar_failure(LoadPhase::Verify, e))?;
    log_startup_read(source, &artifact);
    Ok(artifact)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(crate) fn load_pinned_inherited_archive(
    _source: &InheritedKarArchive,
) -> InputResult<VerifiedKarPleArtifact> {
    Err(InputBindingError::UnsupportedKind)
}

/// The Windows counterpart of the Linux file checks. No sealing and no mode bits exist here, so the form is the
/// same weaker one as Linux's `open_read_only_file`: the pinned length, one regular file, a share mode that keeps
/// every writer out while the process holds the file, and the full SHA-256 plus every payload CRC at load.
#[cfg(target_os = "windows")]
mod win_archive {
    use super::{InputBindingError, InputResult};
    use std::{
        fs::File,
        os::windows::fs::{FileExt, OpenOptionsExt},
        path::Path,
    };

    const FILE_SHARE_READ: u32 = 1;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    pub(super) fn io_error(error: std::io::Error) -> InputBindingError {
        // Only a closed kind and the numeric OS code reach the diagnostic, never a path.
        eprintln!("leleka-kar kind={:?} os_error={:?}", error.kind(), error.raw_os_error());
        InputBindingError::Read
    }

    /// A regular file opened for reading; other readers are allowed, writers are not, reparse points are not followed.
    pub(super) fn open_regular(path: &Path) -> InputResult<File> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .map_err(io_error)?;
        let meta = file.metadata().map_err(io_error)?;
        if !meta.is_file() {
            return Err(InputBindingError::Range);
        }
        Ok(file)
    }

    pub(super) fn open_read_only_archive(path: &Path, expected_bytes: u64) -> InputResult<File> {
        let file = open_regular(path)?;
        check_len(&file, expected_bytes)?;
        Ok(file)
    }

    fn check_len(file: &File, expected_bytes: u64) -> InputResult<()> {
        let meta = file.metadata().map_err(io_error)?;
        if !meta.is_file() || meta.len() != expected_bytes {
            return Err(InputBindingError::Range);
        }
        Ok(())
    }

    /// An independent handle on the admitted archive (reads are positional, so the shared pointer is irrelevant).
    pub(super) fn reopen_read_only_archive(source: &File, expected_bytes: u64) -> InputResult<File> {
        let file = source.try_clone().map_err(io_error)?;
        check_len(&file, expected_bytes)?;
        Ok(file)
    }

    pub(super) fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buffer.is_empty() {
            let count = file.seek_read(buffer, offset)?;
            if count == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            buffer = &mut buffer[count..];
            offset += count as u64;
        }
        Ok(())
    }

    pub(super) fn verify_open_provenance(file: &File, expected_digest: [u8; 32]) -> InputResult<()> {
        use sha2::{Digest, Sha256};
        let length = file.metadata().map_err(io_error)?.len();
        if length == 0 || length > 1024 * 1024 {
            return Err(InputBindingError::Range);
        }
        let mut digest = Sha256::new();
        let mut buffer = [0u8; 64 * 1024];
        let mut offset = 0u64;
        while offset < length {
            let count = usize::try_from((length - offset).min(buffer.len() as u64))
                .map_err(|_| InputBindingError::Range)?;
            read_exact_at(file, &mut buffer[..count], offset).map_err(io_error)?;
            digest.update(&buffer[..count]);
            offset += count as u64;
        }
        if file.metadata().map_err(io_error)?.len() != length || digest.finalize().as_slice() != expected_digest {
            return Err(InputBindingError::Metadata);
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_regular_file_of_the_wrong_length_is_refused_and_reads_are_positional() {
            let dir = std::env::temp_dir().join(format!("leleka-kar-win-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("a.bin");
            std::fs::write(&path, b"abc").unwrap();
            assert!(open_read_only_archive(&path, 3).is_ok());
            assert!(matches!(open_read_only_archive(&path, 4), Err(InputBindingError::Range)));
            let file = open_regular(&path).unwrap();
            let mut buffer = [0u8; 2];
            read_exact_at(&file, &mut buffer, 1).unwrap();
            assert_eq!(&buffer, b"bc");
            assert!(read_exact_at(&file, &mut buffer, 2).is_err());
            drop(file);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn the_share_mode_keeps_writers_out_while_the_archive_is_open() {
            let dir = std::env::temp_dir().join(format!("leleka-kar-win-share-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("b.bin");
            std::fs::write(&path, b"abc").unwrap();
            let file = open_regular(&path).unwrap();
            assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
            drop(file);
            assert!(std::fs::OpenOptions::new().write(true).open(&path).is_ok());
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "qwen4exp_inherited_kar_gpu.rs"]
mod inherited_kar_tests;

#[derive(Clone, Copy)]
pub(crate) struct KarRowPacket {
    payload: [u8; 50],
    partition: u16,
}
impl KarRowPacket {
    pub(crate) fn payload(&self) -> &[u8; 50] {
        &self.payload
    }
    pub(crate) fn partition(&self) -> u16 {
        self.partition
    }
}
/// `KarPleBinding::row_reader`: the PLE rows read from a thread of its own (a duplicate of the archive handle).
pub(crate) struct KarRowReader {
    reader: leleka_model_format::kar::KarPleRowReader,
}
impl KarRowReader {
    pub(crate) fn read_rows(&self, rows: &[u64], max_threads: usize) -> InputResult<Vec<KarRowPacket>> {
        let packets = self.reader.read_rows(rows, max_threads).map_err(error)?;
        Ok(packets
            .into_iter()
            .map(|p| KarRowPacket {
                payload: *p.payload(),
                partition: p.partition(),
            })
            .collect())
    }
}
pub(crate) struct KarPleBinding {
    identity: BindingIdentity,
    archive: RefCell<VerifiedKarPleArtifact>,
    archive_digest: [u8; 32],
    profile_digest: [u8; 32],
    books: Box<[[u16; 4]]>,
}
impl KarPleBinding {
    pub(crate) fn new(
        identity: &BindingIdentity,
        archive: VerifiedKarPleArtifact,
    ) -> InputResult<Self> {
        // These are the same immutable source pins as Qwen4ExpArtifact. A label is insufficient.
        const NATIVE: [[u8; 32]; 2] = NATIVE_DIGESTS;
        if archive.row_count() != PLE_ROWS || archive.native_shard_sha256() != &NATIVE {
            return Err(InputBindingError::Metadata);
        }
        let mut books = Vec::new();
        books
            .try_reserve_exact(archive.partition_books().len())
            .map_err(|_| InputBindingError::Allocation)?;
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
        })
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
        let packets = self
            .archive
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?
            .read_rows(rows)
            .map_err(error)?;
        Ok(packets.map(|p| KarRowPacket {
            payload: *p.payload(),
            partition: p.partition(),
        }))
    }
    /// An owned reader of the same rows for another thread (the prefill's read-ahead of the next chunk's rows).
    pub(crate) fn row_reader(&self) -> InputResult<KarRowReader> {
        let reader = self
            .archive
            .try_borrow()
            .map_err(|_| InputBindingError::Busy)?
            .row_reader()
            .map_err(error)?;
        Ok(KarRowReader { reader })
    }
    /// `read_rows` for any number of rows (the batched prefill's cache misses).
    pub(crate) fn read_rows_batch(&self, rows: &[u64]) -> InputResult<Vec<KarRowPacket>> {
        let packets = self
            .archive
            .try_borrow()
            .map_err(|_| InputBindingError::Busy)?
            .read_rows_batch(rows)
            .map_err(error)?;
        Ok(packets
            .into_iter()
            .map(|p| KarRowPacket {
                payload: *p.payload(),
                partition: p.partition(),
            })
            .collect())
    }
}
fn error(error: KarError) -> InputBindingError {
    match error {
        KarError::Allocation => InputBindingError::Allocation,
        KarError::Io(_) => InputBindingError::Read,
        KarError::Range(_) => InputBindingError::Range,
        KarError::Format(_) | KarError::Integrity(_) | KarError::Profile(_) => {
            InputBindingError::Metadata
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum LoadPhase {
    Profile,
    Source,
    Provenance,
    Freeze,
    Inspect,
    Verify,
    RootMode,
    RootIdentity,
    DirectoryIdentity,
    WriterIdentity,
    DetachIdentity,
    ReaderLength,
    ReaderIdentity,
    ReaderDetached,
    CopyAllocation,
    CopyTrailingBytes,
}

// Every label comes from a closed source-defined class. Neither error Display
// nor error-supplied text is included; diagnostics never alter the typed error.
fn input_diagnostic<W: std::io::Write>(
    sink: &mut W,
    phase: LoadPhase,
    error: InputBindingError,
) -> InputBindingError {
    let _ = writeln!(sink, "leleka-kar phase={phase:?} class={error:?}");
    error
}
fn input_failure(phase: LoadPhase, error: InputBindingError) -> InputBindingError {
    input_diagnostic(&mut std::io::stderr().lock(), phase, error)
}
fn kar_diagnostic<W: std::io::Write>(sink: &mut W, phase: LoadPhase, failure: &KarError) {
    let class = match failure {
        KarError::Allocation => "Allocation",
        KarError::Io(_) => "Io",
        KarError::Range(_) => "Range",
        KarError::Format("KAR header CRC-32 mismatch") => "HeaderCrc",
        KarError::Format(_) => "Format",
        KarError::Integrity("KAR archive/provenance identity mismatch") => "ArchiveIdentity",
        KarError::Integrity("KAR full archive SHA-256 mismatch") => "ArchiveSha",
        KarError::Integrity("KAR payload CRC-32 mismatch") => "PayloadCrc",
        KarError::Integrity("KAR archive length changed") => "ArchiveLength",
        KarError::Integrity("KAR sparse extents SHA-256 mismatch") => "ExtentsSha",
        KarError::Integrity(_) => "Integrity",
        KarError::Profile("KAR PLE partition missing") => "PartitionMissing",
        KarError::Profile("KAR PLE partition/source mapping mismatch") => "PartitionMapping",
        KarError::Profile("KAR PLE nonfinite book") => "BookFinite",
        KarError::Profile(_) => "Profile",
    };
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
fn kar_failure(phase: LoadPhase, failure: KarError) -> InputBindingError {
    kar_diagnostic(&mut std::io::stderr().lock(), phase, &failure);
    error(failure)
}

const NATIVE_DIGESTS: [[u8; 32]; 2] = [
    [
        76, 30, 178, 206, 180, 145, 94, 17, 146, 244, 243, 134, 2, 24, 151, 189, 229, 106, 151,
        244, 10, 11, 183, 139, 184, 100, 101, 224, 247, 210, 172, 163,
    ],
    [
        49, 107, 70, 243, 162, 219, 214, 140, 144, 15, 67, 19, 106, 185, 68, 159, 157, 204, 55, 37,
        223, 216, 199, 148, 132, 124, 32, 75, 193, 97, 225, 19,
    ],
];

/// Candidate expectations from independently verified v4 conversion receipts
/// d51353be and 0d8a4a52. Construction reads no archive and grants no serving
/// capability: retained immutable-source verification remains mandatory.
pub(crate) fn pinned_profile() -> InputResult<KarPleProfile> {
    KarPleProfile::new(pinned_profile_spec()?).map_err(error)
}

fn pinned_parts() -> InputResult<Vec<KarPlePartProvenance>> {
    let mut parts = Vec::new();
    parts
        .try_reserve_exact(2)
        .map_err(|_| InputBindingError::Allocation)?;
    parts.push(KarPlePartProvenance {
        name: "per_layer_token_embd.weight#strata-part-001-of-002".into(),
        row_base: 0,
        row_count: 200_000_000,
        derived_f32_offset: 502_974_615_040,
        derived_f32_sha256: PART0_F32_DIGEST,
    });
    parts.push(KarPlePartProvenance {
        name: "per_layer_token_embd.weight#strata-part-002-of-002".into(),
        row_base: 200_000_000,
        row_count: 120_001_536,
        derived_f32_offset: 630_974_615_040,
        derived_f32_sha256: PART1_F32_DIGEST,
    });
    Ok(parts)
}

fn pinned_profile_spec() -> InputResult<KarPleProfileSpec> {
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

const ARCHIVE_DIGEST: [u8; 32] = [
    0x53, 0x6d, 0x61, 0x2c, 0xa6, 0x0e, 0xab, 0x46, 0x0c, 0xb9, 0x78, 0xf5, 0x17, 0x48, 0xfc, 0x6f,
    0xa4, 0xe9, 0xd6, 0x11, 0xd4, 0x60, 0x1e, 0x77, 0x78, 0x84, 0xe8, 0xb5, 0x13, 0x85, 0xaf, 0xa5,
];

const PROVENANCE_DIGEST: [u8; 32] = [
    0x3e, 0xdc, 0xeb, 0x51, 0x2c, 0x38, 0x6e, 0xa4, 0x55, 0x2a, 0x3e, 0x5d, 0x3d, 0x49, 0xfb, 0xd8,
    0x41, 0xf7, 0xbd, 0x1b, 0x31, 0x4a, 0xeb, 0xa8, 0xb2, 0xa8, 0x7a, 0xc8, 0x11, 0xa8, 0xa6, 0xb5,
];

const VIRTUAL_F32_DIGEST: [u8; 32] = [
    0xc8, 0x9b, 0xfc, 0xea, 0x7b, 0x1c, 0x97, 0x9a, 0xd2, 0xe9, 0xe6, 0x4c, 0x59, 0xfc, 0xc3, 0xc0,
    0x3f, 0xc4, 0x14, 0xb3, 0x45, 0xc5, 0xf4, 0x7f, 0x02, 0x7c, 0xe0, 0xba, 0x99, 0x01, 0x54, 0x79,
];

const PART0_F32_DIGEST: [u8; 32] = [
    0x94, 0xf8, 0x3e, 0x0c, 0x08, 0x1f, 0xd9, 0x2a, 0x82, 0x4c, 0xb7, 0x4a, 0x0d, 0x67, 0xc6, 0xfc,
    0x22, 0x61, 0xaf, 0x10, 0x1d, 0xee, 0x25, 0x1a, 0x41, 0x1a, 0x6b, 0xb5, 0xf0, 0x66, 0x46, 0x81,
];

const PART1_F32_DIGEST: [u8; 32] = [
    0x06, 0x62, 0x37, 0x54, 0xd1, 0x37, 0x3d, 0xd5, 0x0f, 0x21, 0xec, 0x99, 0x38, 0x0f, 0xb3, 0xe7,
    0x82, 0x3e, 0xb3, 0xc9, 0x99, 0x37, 0x00, 0xee, 0x07, 0x19, 0x65, 0x24, 0x2d, 0xc7, 0xeb, 0x15,
];

#[cfg(test)]
mod pinned_profile_tests {
    use super::*;

    #[test]
    #[cfg(not(target_os = "windows"))] // asserts the Linux errno 28 (ENOSPC) mapping to StorageFull
    fn load_diagnostics_redact_causes_and_preserve_typed_failures() {
        struct BrokenSink;
        impl std::io::Write for BrokenSink {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        for (cause, expected, typed) in [
            (
                KarError::Io(std::io::Error::other("SECRET_PATH_CAPTURE")),
                "leleka-kar phase=Verify class=Io kind=Other errno=None\n",
                InputBindingError::Read,
            ),
            (
                KarError::Io(std::io::Error::from_raw_os_error(28)),
                "leleka-kar phase=Verify class=Io kind=StorageFull errno=Some(28)\n",
                InputBindingError::Read,
            ),
            (
                KarError::Integrity("KAR full archive SHA-256 mismatch"),
                "leleka-kar phase=Verify class=ArchiveSha\n",
                InputBindingError::Metadata,
            ),
            (
                KarError::Profile("SECRET_PATH_CAPTURE"),
                "leleka-kar phase=Verify class=Profile\n",
                InputBindingError::Metadata,
            ),
        ] {
            let mut bytes = Vec::new();
            kar_diagnostic(&mut bytes, LoadPhase::Verify, &cause);
            assert_eq!(String::from_utf8(bytes).unwrap(), expected);
            kar_diagnostic(&mut BrokenSink, LoadPhase::Verify, &cause);
            assert_eq!(error(cause), typed);
        }
        let mut bytes = Vec::new();
        assert_eq!(
            input_diagnostic(
                &mut bytes,
                LoadPhase::ReaderDetached,
                InputBindingError::Metadata
            ),
            InputBindingError::Metadata
        );
        assert_eq!(bytes, b"leleka-kar phase=ReaderDetached class=Metadata\n");
        assert_eq!(
            input_diagnostic(
                &mut BrokenSink,
                LoadPhase::ReaderDetached,
                InputBindingError::Metadata
            ),
            InputBindingError::Metadata
        );
    }

    #[test]
    fn pins_match_independent_conversion_receipts() {
        fn hex(bytes: &[u8; 32]) -> String {
            bytes.iter().map(|byte| format!("{byte:02x}")).collect()
        }
        let spec = pinned_profile_spec().unwrap();
        assert_eq!(spec.archive_bytes, 55_295_529_472);
        assert_eq!(spec.virtual_f32_bytes, 707_775_598_080);
        assert_eq!(
            hex(&spec.archive_sha256),
            "536d612ca60eab460cb978f51748fc6fa4e9d611d4601e777884e8b51385afa5"
        );
        assert_eq!(
            hex(&spec.provenance_sha256),
            "3edceb512c386ea4552a3e5d3d49fbd841f7bd1b314aeba8b2a87ac811a8a6b5"
        );
        assert_eq!(
            hex(&spec.virtual_f32_sha256),
            "c89bfcea7b1c979ad2e9e64c59fcc3c03fc414b345c5f47f027ce0ba99015479"
        );
        assert_eq!(
            hex(&spec.native_shard_sha256[0]),
            "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3"
        );
        assert_eq!(
            hex(&spec.native_shard_sha256[1]),
            "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"
        );
        assert_eq!(
            hex(&spec.parts[0].derived_f32_sha256),
            "94f83e0c081fd92a824cb74a0d67c6fc2261af101dee251a411a6bb5f0664681"
        );
        assert_eq!(
            hex(&spec.parts[1].derived_f32_sha256),
            "06623754d1373dd50f21ec99380fb3e7823eb3c9993700ee071965242dc7eb15"
        );
        assert_eq!(
            pinned_profile().unwrap().native_shard_sha256(),
            &NATIVE_DIGESTS
        );
    }

    #[test]
    fn partitions_cover_exact_rows_and_contiguous_virtual_bytes() {
        let spec = pinned_profile_spec().unwrap();
        assert_eq!(spec.parts.len(), 2);
        assert_eq!(
            spec.parts[0].name,
            "per_layer_token_embd.weight#strata-part-001-of-002"
        );
        assert_eq!(
            spec.parts[1].name,
            "per_layer_token_embd.weight#strata-part-002-of-002"
        );
        let mut next_row = 0;
        let mut next_byte = 502_974_615_040;
        for part in &spec.parts {
            assert_eq!(part.row_base, next_row);
            assert_eq!(part.derived_f32_offset, next_byte);
            next_row += part.row_count;
            next_byte += part.row_count * 160 * 4;
        }
        assert_eq!(spec.parts[0].row_count, 200_000_000);
        assert_eq!(spec.parts[1].row_count, 120_001_536);
        assert_eq!(next_row, PLE_ROWS);
        assert_eq!(next_byte, spec.virtual_f32_bytes);
    }
}

/// Freeze a fresh private inode before inspection; never admit the shared source
/// inode as owner-controlled. Only the Linux provisioning path is supported.
#[cfg(target_os = "linux")]
pub(crate) fn load_pinned_archive(
    source: &Path,
    owner_root: &Path,
) -> InputResult<VerifiedKarPleArtifact> {
    let profile = pinned_profile().map_err(|e| input_failure(LoadPhase::Profile, e))?;
    let mut source_file = private_copy::open_regular(source, Some(55_295_529_472))
        .map_err(|e| input_failure(LoadPhase::Source, e))?;
    verify_pinned_provenance(source).map_err(|e| input_failure(LoadPhase::Provenance, e))?;
    let reader = private_copy::freeze(&mut source_file, owner_root, 55_295_529_472)
        .map_err(|e| input_failure(LoadPhase::Freeze, e))?;
    let inspection = leleka_model_format::kar::KarInspection::inspect(reader)
        .map_err(|e| kar_failure(LoadPhase::Inspect, e))?;
    // freeze() returns an owner-controlled immutable snapshot: Linux verifies
    // irrevocable seals; the macOS test path closes its writer and detaches names.
    VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), profile)
        .map_err(|e| kar_failure(LoadPhase::Verify, e))
}

#[cfg(target_os = "linux")]
fn verify_pinned_provenance(source: &Path) -> InputResult<()> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut name = source.as_os_str().to_os_string();
    name.push(".provenance.json");
    let mut file = private_copy::open_regular(Path::new(&name), None)?;
    let length = file
        .metadata()
        .map_err(private_copy::provenance_error)?
        .len();
    if length == 0 || length > 1024 * 1024 {
        return Err(InputBindingError::Range);
    }
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(private_copy::provenance_error)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > length {
            return Err(InputBindingError::Range);
        }
        digest.update(&buffer[..count]);
    }
    if total != length || digest.finalize().as_slice() != PROVENANCE_DIGEST {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn load_pinned_archive(
    _source: &Path,
    _owner_root: &Path,
) -> InputResult<VerifiedKarPleArtifact> {
    Err(InputBindingError::UnsupportedKind)
}

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
mod private_copy {
    use super::{InputBindingError, InputResult, LoadPhase, input_failure};
    #[cfg(target_os = "linux")]
    use std::io::Seek;
    #[cfg(target_os = "macos")]
    use std::{fs::Permissions, os::unix::fs::PermissionsExt};
    #[cfg(any(target_os = "macos", test))]
    use std::{
        fs::{self, DirBuilder},
        os::unix::fs::DirBuilderExt,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };
    use std::{
        fs::{File, Metadata, OpenOptions},
        io::{Read, Write},
        os::unix::fs::{MetadataExt, OpenOptionsExt},
        path::Path,
    };

    // Linux UAPI values, with macOS values only for the tiny offline unit tests.
    #[cfg(target_os = "linux")]
    const SOURCE_FLAGS: i32 = 0x20000 | 0x800; // O_NOFOLLOW | O_NONBLOCK
    #[cfg(target_os = "macos")]
    const SOURCE_FLAGS: i32 = 0x100 | 0x4; // O_NOFOLLOW | O_NONBLOCK
    const COPY_BUFFER: usize = 8 * 1024 * 1024;
    #[cfg(any(target_os = "macos", test))]
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    type Inode = (u64, u64);

    fn inode(meta: &Metadata) -> Inode {
        (meta.dev(), meta.ino())
    }
    #[derive(Clone, Copy, Debug)]
    enum IoPhase {
        SourceOpen,
        SourceMetadata,
        Provenance,
        RootMetadata,
        RootCanonical,
        Create,
        DirectoryMetadata,
        WriterOpen,
        WriterMetadata,
        DetachedMetadata,
        CopyRead,
        CopyWrite,
        CopyEof,
        Sync,
        Seal,
        OpenReader,
        Unlink,
    }

    // ErrorDisplay can contain an operator path or arbitrary source text.
    // Only a closed phase/kind and numeric OS code reach this diagnostic.
    fn diagnostic<W: Write>(sink: &mut W, phase: IoPhase, error: &std::io::Error) {
        let _ = writeln!(
            sink,
            "leleka-kar phase={phase:?} kind={:?} errno={:?}",
            error.kind(),
            error.raw_os_error()
        );
    }
    fn report_io(phase: IoPhase, error: &std::io::Error) {
        diagnostic(&mut std::io::stderr().lock(), phase, error);
    }
    fn phase_error(phase: IoPhase, error: std::io::Error) -> InputBindingError {
        report_io(phase, &error);
        InputBindingError::Read
    }
    pub(super) fn provenance_error(error: std::io::Error) -> InputBindingError {
        phase_error(IoPhase::Provenance, error)
    }

    pub(super) fn open_regular(path: &Path, bytes: Option<u64>) -> InputResult<File> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(SOURCE_FLAGS)
            .open(path)
            .map_err(|e| phase_error(IoPhase::SourceOpen, e))?;
        let meta = file
            .metadata()
            .map_err(|e| phase_error(IoPhase::SourceMetadata, e))?;
        if !meta.is_file() || bytes.is_some_and(|size| meta.len() != size) {
            return Err(InputBindingError::Range);
        }
        Ok(file)
    }

    #[cfg(target_os = "macos")]
    fn protected_root(path: &Path) -> InputResult<(PathBuf, u32)> {
        let meta = fs::symlink_metadata(path).map_err(|e| phase_error(IoPhase::RootMetadata, e))?;
        if !meta.is_dir() || meta.permissions().mode() & 0o7777 != 0o700 {
            return Err(input_failure(
                LoadPhase::RootMode,
                InputBindingError::Metadata,
            ));
        }
        let canonical = path
            .canonicalize()
            .map_err(|e| phase_error(IoPhase::RootCanonical, e))?;
        if inode(&meta)
            != inode(&fs::metadata(&canonical).map_err(|e| phase_error(IoPhase::RootMetadata, e))?)
        {
            return Err(input_failure(
                LoadPhase::RootIdentity,
                InputBindingError::Metadata,
            ));
        }
        Ok((canonical, meta.uid()))
    }

    #[cfg(target_os = "macos")]
    struct OwnedCopy {
        directory: PathBuf,
        path: PathBuf,
        directory_inode: Inode,
        file_inode: Option<Inode>,
    }
    #[cfg(target_os = "macos")]
    impl OwnedCopy {
        fn create(root: &Path, uid: u32) -> InputResult<Self> {
            for _ in 0..128 {
                let serial = SEQUENCE.fetch_add(1, Ordering::Relaxed);
                let directory = root.join(format!(".leleka-kar-{}-{serial}", std::process::id()));
                match DirBuilder::new().mode(0o700).create(&directory) {
                    Ok(()) => return Self::created(directory, uid),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(phase_error(IoPhase::Create, e)),
                }
            }
            Err(InputBindingError::Busy)
        }

        fn created(directory: PathBuf, uid: u32) -> InputResult<Self> {
            let meta = fs::symlink_metadata(&directory)
                .map_err(|e| phase_error(IoPhase::DirectoryMetadata, e))?;
            let own = Self {
                path: directory.join("archive.kar"),
                directory,
                directory_inode: inode(&meta),
                file_inode: None,
            };
            if !meta.is_dir() || meta.uid() != uid || meta.mode() & 0o7777 != 0o700 {
                return Err(input_failure(
                    LoadPhase::DirectoryIdentity,
                    InputBindingError::Metadata,
                ));
            }
            Ok(own)
        }

        fn writer(&mut self, uid: u32) -> InputResult<File> {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(SOURCE_FLAGS)
                .open(&self.path)
                .map_err(|e| phase_error(IoPhase::WriterOpen, e))?;
            let meta = file
                .metadata()
                .map_err(|e| phase_error(IoPhase::WriterMetadata, e))?;
            self.file_inode = Some(inode(&meta));
            if !meta.is_file()
                || meta.uid() != uid
                || meta.mode() & 0o7777 != 0o600
                || meta.nlink() != 1
            {
                return Err(input_failure(
                    LoadPhase::WriterIdentity,
                    InputBindingError::Metadata,
                ));
            }
            Ok(file)
        }

        fn detach(&mut self) -> InputResult<()> {
            if !self.owns_directory() || !self.owns_file() {
                return Err(input_failure(
                    LoadPhase::DetachIdentity,
                    InputBindingError::Metadata,
                ));
            }
            fs::remove_file(&self.path).map_err(|e| phase_error(IoPhase::Unlink, e))?;
            self.file_inode = None;
            fs::remove_dir(&self.directory).map_err(|e| phase_error(IoPhase::Unlink, e))?;
            Ok(())
        }
        fn owns_directory(&self) -> bool {
            fs::symlink_metadata(&self.directory)
                .is_ok_and(|m| m.is_dir() && inode(&m) == self.directory_inode)
        }
        fn owns_file(&self) -> bool {
            fs::symlink_metadata(&self.path)
                .is_ok_and(|m| m.is_file() && Some(inode(&m)) == self.file_inode)
        }
    }
    #[cfg(target_os = "macos")]
    impl Drop for OwnedCopy {
        fn drop(&mut self) {
            if self.owns_directory() {
                if self.owns_file() {
                    let _ = fs::remove_file(&self.path);
                }
                let _ = fs::remove_dir(&self.directory);
            }
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn freeze(source: &mut File, _owner_root: &Path, bytes: u64) -> InputResult<File> {
        use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, fcntl_get_seals, memfd_create};
        // Safe OwnedFd -> File conversion transfers ownership exactly once.
        // No pathname, filesystem quota, permission change or privileged call
        // is needed. Unsupported/failed sealing refuses admission outright.
        let fd = memfd_create(
            "leleka-kar",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .map_err(|e| phase_error(IoPhase::Create, e.into()))?;
        let mut writer = File::from(fd);
        copy_exact(source, &mut writer, bytes)?;
        writer
            .sync_all()
            .map_err(|e| phase_error(IoPhase::Sync, e))?;
        let required = SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL;
        fcntl_add_seals(&writer, required).map_err(|e| phase_error(IoPhase::Seal, e.into()))?;
        let actual = fcntl_get_seals(&writer).map_err(|e| phase_error(IoPhase::Seal, e.into()))?;
        if !actual.contains(required) {
            return Err(input_failure(
                LoadPhase::ReaderIdentity,
                InputBindingError::Metadata,
            ));
        }
        let meta = writer
            .metadata()
            .map_err(|e| phase_error(IoPhase::WriterMetadata, e))?;
        if !meta.is_file() || meta.len() != bytes {
            return Err(input_failure(
                LoadPhase::ReaderLength,
                InputBindingError::Range,
            ));
        }
        if meta.nlink() != 0 {
            return Err(input_failure(
                LoadPhase::ReaderDetached,
                InputBindingError::Metadata,
            ));
        }
        // A cloned descriptor retains the same sealed inode. Its access mode
        // cannot bypass the kernel seals. Close the copy writer before return.
        let mut reader = writer
            .try_clone()
            .map_err(|e| phase_error(IoPhase::OpenReader, e))?;
        drop(writer);
        reader
            .rewind()
            .map_err(|e| phase_error(IoPhase::OpenReader, e))?;
        Ok(reader)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn freeze(source: &mut File, owner_root: &Path, bytes: u64) -> InputResult<File> {
        let (root, uid) = protected_root(owner_root)?;
        let mut own = OwnedCopy::create(&root, uid)?;
        let mut writer = own.writer(uid)?;
        copy_exact(source, &mut writer, bytes)?;
        writer
            .sync_all()
            .map_err(|e| phase_error(IoPhase::Sync, e))?;
        writer
            .set_permissions(Permissions::from_mode(0o400))
            .map_err(|e| phase_error(IoPhase::Seal, e))?;
        let reader = checked_reader(&own, bytes)?;
        drop(writer);
        own.detach()?;
        if reader
            .metadata()
            .map_err(|e| phase_error(IoPhase::DetachedMetadata, e))?
            .nlink()
            != 0
        {
            return Err(input_failure(
                LoadPhase::ReaderDetached,
                InputBindingError::Metadata,
            ));
        }
        Ok(reader)
    }

    #[cfg(target_os = "macos")]
    fn checked_reader(own: &OwnedCopy, bytes: u64) -> InputResult<File> {
        let reader = OpenOptions::new()
            .read(true)
            .custom_flags(SOURCE_FLAGS)
            .open(&own.path)
            .map_err(|e| phase_error(IoPhase::OpenReader, e))?;
        let meta = reader
            .metadata()
            .map_err(|e| phase_error(IoPhase::OpenReader, e))?;
        // Preserve open_regular's exact file/length refusal separately from
        // the existing inode/mode/link checks below.
        if !meta.is_file() || meta.len() != bytes {
            return Err(input_failure(
                LoadPhase::ReaderLength,
                InputBindingError::Range,
            ));
        }
        if Some(inode(&meta)) != own.file_inode
            || meta.mode() & 0o7777 != 0o400
            || meta.nlink() != 1
        {
            return Err(input_failure(
                LoadPhase::ReaderIdentity,
                InputBindingError::Metadata,
            ));
        }
        Ok(reader)
    }

    fn copy_exact<R: Read, W: Write>(
        source: &mut R,
        destination: &mut W,
        bytes: u64,
    ) -> InputResult<()> {
        copy_exact_reporting(source, destination, bytes, report_io)
    }

    fn copy_exact_reporting<R: Read, W: Write, F: FnMut(IoPhase, &std::io::Error)>(
        source: &mut R,
        destination: &mut W,
        bytes: u64,
        mut report: F,
    ) -> InputResult<()> {
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(COPY_BUFFER)
            .map_err(|_| input_failure(LoadPhase::CopyAllocation, InputBindingError::Allocation))?;
        buffer.resize(COPY_BUFFER, 0);
        let mut remaining = bytes;
        while remaining != 0 {
            let count = remaining.min(COPY_BUFFER as u64) as usize;
            source.read_exact(&mut buffer[..count]).map_err(|e| {
                report(IoPhase::CopyRead, &e);
                InputBindingError::Read
            })?;
            destination.write_all(&buffer[..count]).map_err(|e| {
                report(IoPhase::CopyWrite, &e);
                InputBindingError::Read
            })?;
            remaining -= count as u64;
        }
        if source.read(&mut buffer[..1]).map_err(|e| {
            report(IoPhase::CopyEof, &e);
            InputBindingError::Read
        })? != 0
        {
            return Err(input_failure(
                LoadPhase::CopyTrailingBytes,
                InputBindingError::Range,
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    mod private_loader_tests {
        use super::*;
        use std::io::{Cursor, Seek, SeekFrom};
        use std::os::unix::fs::symlink;

        #[test]
        fn short_write_diagnostics_preserve_error_and_redact_source() {
            struct ShortWriter {
                bytes: Vec<u8>,
                failure: Option<std::io::Error>,
            }
            impl Write for ShortWriter {
                fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                    if self.bytes.is_empty() {
                        let count = bytes.len().min(3);
                        self.bytes.extend_from_slice(&bytes[..count]);
                        Ok(count)
                    } else {
                        Err(self.failure.take().expect("one injected write failure"))
                    }
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            struct BrokenSink;
            impl Write for BrokenSink {
                fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                    Err(std::io::ErrorKind::BrokenPipe.into())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            for (error, expected) in [
                (
                    std::io::Error::other("SECRET_OPERATOR_PATH_AND_CAPTURE"),
                    "leleka-kar phase=CopyWrite kind=Other errno=None\n",
                ),
                (
                    std::io::Error::from_raw_os_error(28),
                    "leleka-kar phase=CopyWrite kind=StorageFull errno=Some(28)\n",
                ),
            ] {
                let mut writer = ShortWriter {
                    bytes: Vec::new(),
                    failure: Some(error),
                };
                let mut captured = Vec::new();
                let result = copy_exact_reporting(
                    &mut Cursor::new(b"abcdef"),
                    &mut writer,
                    6,
                    |phase, error| diagnostic(&mut captured, phase, error),
                );
                assert!(matches!(result, Err(InputBindingError::Read)));
                assert_eq!(writer.bytes, b"abc");
                assert_eq!(captured, expected.as_bytes());
                assert!(!captured.windows(6).any(|w| w == b"SECRET"));
            }
            let mut writer = ShortWriter {
                bytes: Vec::new(),
                failure: Some(std::io::Error::other("PRIVATE_ERROR_DETAIL")),
            };
            let result = copy_exact_reporting(
                &mut Cursor::new(b"abcdef"),
                &mut writer,
                6,
                |phase, error| diagnostic(&mut BrokenSink, phase, error),
            );
            assert!(matches!(result, Err(InputBindingError::Read)));
            assert_eq!(writer.bytes, b"abc");
        }

        struct Fixture(PathBuf);
        impl Fixture {
            fn new() -> Self {
                let parent =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/stra161-loader");
                fs::create_dir_all(&parent).unwrap();
                loop {
                    let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
                    let root = parent.join(format!("test-{}-{id}", std::process::id()));
                    match DirBuilder::new().mode(0o700).create(&root) {
                        Ok(()) => return Self(root),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                        Err(e) => panic!("fixture creation failed: {e}"),
                    }
                }
            }
            fn source(&self, bytes: &[u8]) -> File {
                let path = self.0.join("source.kar");
                fs::write(&path, bytes).unwrap();
                open_regular(&path, Some(bytes.len() as u64)).unwrap()
            }
            fn children(&self) -> Vec<PathBuf> {
                fs::read_dir(&self.0)
                    .unwrap()
                    .map(|x| x.unwrap().path())
                    .collect()
            }
        }
        impl Drop for Fixture {
            fn drop(&mut self) {
                fs::remove_dir_all(&self.0).unwrap();
            }
        }

        #[test]
        #[cfg(target_os = "macos")]
        fn copy_is_unnamed_readonly_and_independent_of_source() {
            let fixture = Fixture::new();
            let source_path = fixture.0.join("source.kar");
            let mut source = fixture.source(b"frozen");
            let source_inode = inode(&source.metadata().unwrap());
            let mut copy = freeze(&mut source, &fixture.0, 6).unwrap();
            assert_ne!(inode(&copy.metadata().unwrap()), source_inode);
            assert_eq!(copy.metadata().unwrap().nlink(), 0);
            assert_eq!(copy.metadata().unwrap().mode() & 0o7777, 0o400);
            assert_eq!(fixture.children(), vec![source_path.clone()]);
            assert!((&copy).write_all(b"overwrite").is_err());
            fs::write(source_path, b"edited").unwrap();
            let mut content = Vec::new();
            copy.read_to_end(&mut content).unwrap();
            assert_eq!(content, b"frozen");
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn linux_memfd_snapshot_is_independent_and_irrevocably_sealed() {
            use rustix::fs::{SealFlags, fcntl_add_seals, fcntl_get_seals};
            let fixture = Fixture::new();
            let source_path = fixture.0.join("source.kar");
            let mut source = fixture.source(b"frozen");
            let source_inode = inode(&source.metadata().unwrap());
            // A nonexistent staging root proves Linux does not depend on it.
            let mut copy = freeze(&mut source, &fixture.0.join("absent"), 6).unwrap();
            assert_ne!(inode(&copy.metadata().unwrap()), source_inode);
            assert_eq!(copy.metadata().unwrap().len(), 6);
            assert_eq!(copy.metadata().unwrap().nlink(), 0);
            assert_eq!(fixture.children(), vec![source_path.clone()]);
            fs::write(&source_path, b"edited").unwrap();
            let mut content = Vec::new();
            copy.read_to_end(&mut content).unwrap();
            assert_eq!(content, b"frozen");
            copy.rewind().unwrap();
            assert!((&copy).write_all(b"changed").is_err());
            assert!(copy.set_len(7).is_err());
            assert!(copy.set_len(5).is_err());
            let required = SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL;
            assert!(fcntl_get_seals(&copy).unwrap().contains(required));
            // Linux seals are only additive; SEAL prevents even an empty
            // alteration request, and the full required set remains intact.
            assert!(fcntl_add_seals(&copy, SealFlags::empty()).is_err());
            assert!(fcntl_get_seals(&copy).unwrap().contains(required));
            content.clear();
            copy.read_to_end(&mut content).unwrap();
            assert_eq!(content, b"frozen");
        }

        #[test]
        fn truncated_or_extra_copy_never_leaves_private_partial() {
            for expected in [2, 4] {
                let fixture = Fixture::new();
                let mut source = fixture.source(b"abc");
                assert!(freeze(&mut source, &fixture.0, expected).is_err());
                assert_eq!(fixture.children(), vec![fixture.0.join("source.kar")]);
                let mut unchanged = Vec::new();
                source.seek(SeekFrom::Start(0)).unwrap();
                source.read_to_end(&mut unchanged).unwrap();
                assert_eq!(unchanged, b"abc");
            }
        }

        #[test]
        fn exact_copy_checks_eof_and_write_failure() {
            assert!(copy_exact(&mut Cursor::new(b"ab"), &mut Vec::new(), 3).is_err());
            assert!(copy_exact(&mut Cursor::new(b"abcd"), &mut Vec::new(), 3).is_err());
            assert!(copy_exact(&mut Cursor::new(b"abc"), &mut &mut [0u8; 1][..], 3).is_err());
        }

        #[test]
        fn symlink_nonregular_and_wrong_length_are_refused() {
            let fixture = Fixture::new();
            drop(fixture.source(b"abc"));
            let link = fixture.0.join("link.kar");
            symlink(fixture.0.join("source.kar"), &link).unwrap();
            assert!(open_regular(&link, Some(3)).is_err());
            assert!(open_regular(&fixture.0, None).is_err());
            assert!(open_regular(&fixture.0.join("source.kar"), Some(2)).is_err());
            let root_link = fixture.0.join("root-link");
            symlink(&fixture.0, &root_link).unwrap();
            #[cfg(target_os = "macos")]
            {
                assert!(protected_root(&root_link).is_err());
                fs::set_permissions(&fixture.0, Permissions::from_mode(0o755)).unwrap();
                assert!(protected_root(&fixture.0).is_err());
            }
        }

        #[test]
        #[cfg(target_os = "macos")]
        fn failed_directory_cleanup_refuses_and_preserves_other_content() {
            let fixture = Fixture::new();
            let uid = fs::metadata(&fixture.0).unwrap().uid();
            let mut own = OwnedCopy::create(&fixture.0, uid).unwrap();
            let writer = own.writer(uid).unwrap();
            drop(writer);
            let sentinel = own.directory.join("unowned-sentinel");
            fs::write(&sentinel, b"preserve").unwrap();
            assert_eq!(own.detach(), Err(InputBindingError::Read));
            drop(own);
            assert_eq!(fs::read(sentinel).unwrap(), b"preserve");
        }

        #[test]
        #[cfg(target_os = "macos")]
        fn cleanup_does_not_delete_replaced_file_inode() {
            let fixture = Fixture::new();
            let uid = fs::metadata(&fixture.0).unwrap().uid();
            let mut own = OwnedCopy::create(&fixture.0, uid).unwrap();
            let writer = own.writer(uid).unwrap();
            let path = own.path.clone();
            fs::remove_file(&path).unwrap();
            fs::write(&path, b"replacement").unwrap();
            assert_eq!(own.detach(), Err(InputBindingError::Metadata));
            drop(own);
            assert_eq!(fs::read(path).unwrap(), b"replacement");
            drop(writer);
        }
    }
}

impl InheritedKarArchive {
    /// Crate-private metadata observation for provisional digest-stream capture.
    /// This is the actual retained immutable operator archive, not a producer
    /// certificate; full KAR hash/provenance admission still runs at binding.
    pub(crate) fn expert_capture_observation(&self) -> &File { &self.archive }
}
