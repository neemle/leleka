//! The KAR PLE archive handed down by the parent process: a sealed memfd, a sparse extent map or an ordinary read-only
//! file. Opening it checks the kind, length, links, owner and permission bits; readers are independent reopens of it.

use super::{
    ARCHIVE_DIGEST, File, InheritedKarArchive, InputBindingError, InputResult, PINNED_ARCHIVE_BYTES, PROVENANCE_DIGEST,
    Path, PathBuf, SparseArchive,
};
#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
use super::private_copy;
#[cfg(target_os = "windows")]
use super::win_archive;
use leleka_model_format::weight_source::{BackingKind, FileWeightSource, Verification, WeightIdentity};

#[cfg(test)]
mod weight_source_tests;

impl InheritedKarArchive {
    #[cfg(target_os = "linux")]
    pub fn open(fd: u32, provenance: PathBuf) -> Result<Self, &'static str> {
        let archive = open_sealed_archive_fd(fd, PINNED_ARCHIVE_BYTES)
            .map_err(|_| "inherited KAR descriptor is not a pinned sealed archive")?;
        let provenance = private_copy::open_regular(&provenance, None)
            .map_err(|_| "inherited KAR provenance is not a regular file")?;
        verify_open_provenance(&provenance, PROVENANCE_DIGEST)
            .map_err(|_| "inherited KAR provenance verification failed")?;
        Ok(Self { archive, provenance, file_backed: false, sparse: None })
    }

    /// `open` for a memfd that holds only the extents the serve path reads (`memfd_extents: ple_only`;
    /// **experimental**, off by default). Admission is the same (a sealed, unlinked memfd of the pinned length); what
    /// changes is the verification (`load_pinned_inherited_archive`): the digest of the extents stands in for the
    /// archive's SHA-256, and the memory governor locks and heals the extents only. `extents_sha256` comes from the
    /// supervisor (`--kar-sparse-extents-sha256`); when the binary carries a pinned digest the two must agree.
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
        let provenance =
            private_copy::open_regular(&provenance, None).map_err(|_| "KAR provenance is not a regular file")?;
        verify_open_provenance(&provenance, PROVENANCE_DIGEST).map_err(|_| "KAR provenance verification failed")?;
        Ok(Self { archive, provenance, file_backed: true, sparse: None })
    }

    #[cfg(target_os = "windows")]
    pub fn open_read_only_file(archive: &Path, provenance: PathBuf) -> Result<Self, &'static str> {
        let archive = win_archive::open_read_only_archive(archive, PINNED_ARCHIVE_BYTES)
            .map_err(|_| "KAR archive file is not the pinned read-only archive")?;
        let provenance = win_archive::open_regular(&provenance).map_err(|_| "KAR provenance is not a regular file")?;
        win_archive::verify_open_provenance(&provenance, PROVENANCE_DIGEST)
            .map_err(|_| "KAR provenance verification failed")?;
        Ok(Self { archive, provenance, file_backed: true, sparse: None })
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    pub fn open_read_only_file(_archive: &Path, _provenance: PathBuf) -> Result<Self, &'static str> {
        Err("KAR archive file requires Linux or Windows")
    }

    /// The admitted archive as a `WeightSource`: the descriptor is borrowed, so the 55 GB stay in the sealed memfd or
    /// in the file and no second copy is made. Admission verified nothing yet (`load_pinned_inherited_archive` does),
    /// so the identity says `Unverified`; the digest is the pinned one, or the pinned digest of the extents when the
    /// memfd is sparse.
    pub(crate) fn weight_source(&self) -> FileWeightSource<&File> {
        let sha256 = self.sparse.as_ref().map_or(ARCHIVE_DIGEST, |sparse| sparse.extents_sha256);
        let backing = if self.file_backed { BackingKind::File } else { BackingKind::SealedMemfd };
        let identity =
            WeightIdentity { sha256, bytes: PINNED_ARCHIVE_BYTES, verification: Verification::Unverified, backing };
        FileWeightSource::new(&self.archive, identity)
    }

    /// The admitted archive handle, for the memory governor's mapping (it is never read through it: the governor maps
    /// the descriptor only to lock it and to count its swapped pages).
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
pub(super) fn open_sealed_archive_fd(fd: u32, expected_bytes: u64) -> InputResult<File> {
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
    if !rustix::fs::fcntl_get_seals(&file).map_err(|_| InputBindingError::Read)?.contains(required) {
        return Err(InputBindingError::Metadata);
    }
    Ok(file)
}

/// An ordinary archive file for `InheritedKarArchive::open_read_only_file`: regular, the pinned length, one
/// link, owned by this user, no write permission bits for anyone.
#[cfg(target_os = "linux")]
pub(super) fn open_read_only_archive(path: &Path, expected_bytes: u64) -> InputResult<File> {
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
pub(super) fn check_read_only_archive(file: &File, expected_bytes: u64) -> InputResult<()> {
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
pub(super) fn reopen_read_only_archive(source: &File, expected_bytes: u64) -> InputResult<File> {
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
pub(super) fn verify_open_provenance(file: &File, expected_digest: [u8; 32]) -> InputResult<()> {
    use sha2::Digest;
    let meta = file.metadata().map_err(private_copy::provenance_error)?;
    let length = meta.len();
    if !meta.is_file() || length == 0 || length > 1024 * 1024 {
        return Err(InputBindingError::Range);
    }
    let digest = hash_file(file, length)?;
    if file.metadata().map_err(private_copy::provenance_error)?.len() != length
        || digest.finalize().as_slice() != expected_digest
    {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}

/// SHA-256 state over the first `length` bytes of the file, read in 64 KiB blocks.
#[cfg(target_os = "linux")]
fn hash_file(file: &File, length: u64) -> InputResult<sha2::Sha256> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::FileExt;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut offset = 0u64;
    while offset < length {
        let count =
            usize::try_from((length - offset).min(buffer.len() as u64)).map_err(|_| InputBindingError::Range)?;
        file.read_exact_at(&mut buffer[..count], offset).map_err(private_copy::provenance_error)?;
        digest.update(&buffer[..count]);
        offset += count as u64;
    }
    Ok(digest)
}
