//! The private copy of a source file as an owned inode: create, write, seal, reopen read-only and detach, with the
//! checks that the sealed inode is the one this owner created and that no name refers to it any more.

use super::{
    File, Inode, InputBindingError, InputResult, IoPhase, LoadPhase, Metadata, MetadataExt, OpenOptions,
    OpenOptionsExt, Path, SOURCE_FLAGS, Seek, Write, copy_exact, input_failure,
};
#[cfg(not(target_os = "linux"))]
use super::{Read, checked_reader};

pub(super) fn inode(meta: &Metadata) -> Inode {
    (meta.dev(), meta.ino())
}

// ErrorDisplay can contain an operator path or arbitrary source text.
// Only a closed phase/kind and numeric OS code reach this diagnostic.
pub(super) fn diagnostic<W: Write>(sink: &mut W, phase: IoPhase, error: &std::io::Error) {
    let _ = writeln!(sink, "leleka-kar phase={phase:?} kind={:?} errno={:?}", error.kind(), error.raw_os_error());
}
pub(super) fn report_io(phase: IoPhase, error: &std::io::Error) {
    diagnostic(&mut std::io::stderr().lock(), phase, error);
}
pub(super) fn phase_error(phase: IoPhase, error: std::io::Error) -> InputBindingError {
    report_io(phase, &error);
    InputBindingError::Read
}
pub(in super::super) fn provenance_error(error: std::io::Error) -> InputBindingError {
    phase_error(IoPhase::Provenance, error)
}

pub(in super::super) fn open_regular(path: &Path, bytes: Option<u64>) -> InputResult<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(SOURCE_FLAGS)
        .open(path)
        .map_err(|e| phase_error(IoPhase::SourceOpen, e))?;
    let meta = file.metadata().map_err(|e| phase_error(IoPhase::SourceMetadata, e))?;
    if !meta.is_file() || bytes.is_some_and(|size| meta.len() != size) {
        return Err(InputBindingError::Range);
    }
    Ok(file)
}

#[cfg(target_os = "macos")]
pub(super) fn protected_root(path: &Path) -> InputResult<(PathBuf, u32)> {
    let meta = fs::symlink_metadata(path).map_err(|e| phase_error(IoPhase::RootMetadata, e))?;
    if !meta.is_dir() || meta.permissions().mode() & 0o7777 != 0o700 {
        return Err(input_failure(LoadPhase::RootMode, InputBindingError::Metadata));
    }
    let canonical = path.canonicalize().map_err(|e| phase_error(IoPhase::RootCanonical, e))?;
    if inode(&meta) != inode(&fs::metadata(&canonical).map_err(|e| phase_error(IoPhase::RootMetadata, e))?) {
        return Err(input_failure(LoadPhase::RootIdentity, InputBindingError::Metadata));
    }
    Ok((canonical, meta.uid()))
}
#[cfg(target_os = "macos")]
impl OwnedCopy {
    pub(super) fn create(root: &Path, uid: u32) -> InputResult<Self> {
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

    pub(super) fn created(directory: PathBuf, uid: u32) -> InputResult<Self> {
        let meta = fs::symlink_metadata(&directory).map_err(|e| phase_error(IoPhase::DirectoryMetadata, e))?;
        let own =
            Self { path: directory.join("archive.kar"), directory, directory_inode: inode(&meta), file_inode: None };
        if !meta.is_dir() || meta.uid() != uid || meta.mode() & 0o7777 != 0o700 {
            return Err(input_failure(LoadPhase::DirectoryIdentity, InputBindingError::Metadata));
        }
        Ok(own)
    }

    pub(super) fn writer(&mut self, uid: u32) -> InputResult<File> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(SOURCE_FLAGS)
            .open(&self.path)
            .map_err(|e| phase_error(IoPhase::WriterOpen, e))?;
        let meta = file.metadata().map_err(|e| phase_error(IoPhase::WriterMetadata, e))?;
        self.file_inode = Some(inode(&meta));
        if !meta.is_file() || meta.uid() != uid || meta.mode() & 0o7777 != 0o600 || meta.nlink() != 1 {
            return Err(input_failure(LoadPhase::WriterIdentity, InputBindingError::Metadata));
        }
        Ok(file)
    }

    pub(super) fn detach(&mut self) -> InputResult<()> {
        if !self.owns_directory() || !self.owns_file() {
            return Err(input_failure(LoadPhase::DetachIdentity, InputBindingError::Metadata));
        }
        fs::remove_file(&self.path).map_err(|e| phase_error(IoPhase::Unlink, e))?;
        self.file_inode = None;
        fs::remove_dir(&self.directory).map_err(|e| phase_error(IoPhase::Unlink, e))?;
        Ok(())
    }
    pub(super) fn owns_directory(&self) -> bool {
        fs::symlink_metadata(&self.directory).is_ok_and(|m| m.is_dir() && inode(&m) == self.directory_inode)
    }
    pub(super) fn owns_file(&self) -> bool {
        fs::symlink_metadata(&self.path).is_ok_and(|m| m.is_file() && Some(inode(&m)) == self.file_inode)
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
pub(in super::super) fn freeze(source: &mut File, _owner_root: &Path, bytes: u64) -> InputResult<File> {
    use rustix::fs::{MemfdFlags, memfd_create};
    // Safe OwnedFd -> File conversion transfers ownership exactly once.
    // No pathname, filesystem quota, permission change or privileged call
    // is needed. Unsupported/failed sealing refuses admission outright.
    let fd = memfd_create("leleka-kar", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
        .map_err(|e| phase_error(IoPhase::Create, e.into()))?;
    let mut writer = File::from(fd);
    copy_exact(source, &mut writer, bytes)?;
    writer.sync_all().map_err(|e| phase_error(IoPhase::Sync, e))?;
    seal_writer(&writer)?;
    check_sealed_writer(&writer, bytes)?;
    // A cloned descriptor retains the same sealed inode. Its access mode
    // cannot bypass the kernel seals. Close the copy writer before return.
    let mut reader = writer.try_clone().map_err(|e| phase_error(IoPhase::OpenReader, e))?;
    drop(writer);
    reader.rewind().map_err(|e| phase_error(IoPhase::OpenReader, e))?;
    Ok(reader)
}

/// Adds every irreversible seal and checks that the kernel reports all of them.
#[cfg(target_os = "linux")]
fn seal_writer(writer: &File) -> InputResult<()> {
    use rustix::fs::{SealFlags, fcntl_add_seals, fcntl_get_seals};
    let required = SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL;
    fcntl_add_seals(writer, required).map_err(|e| phase_error(IoPhase::Seal, e.into()))?;
    let actual = fcntl_get_seals(writer).map_err(|e| phase_error(IoPhase::Seal, e.into()))?;
    if !actual.contains(required) {
        return Err(input_failure(LoadPhase::ReaderIdentity, InputBindingError::Metadata));
    }
    Ok(())
}

/// The sealed memfd is a regular file of exactly `bytes` that no name refers to.
#[cfg(target_os = "linux")]
fn check_sealed_writer(writer: &File, bytes: u64) -> InputResult<()> {
    let meta = writer.metadata().map_err(|e| phase_error(IoPhase::WriterMetadata, e))?;
    if !meta.is_file() || meta.len() != bytes {
        return Err(input_failure(LoadPhase::ReaderLength, InputBindingError::Range));
    }
    if meta.nlink() != 0 {
        return Err(input_failure(LoadPhase::ReaderDetached, InputBindingError::Metadata));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in super::super) fn freeze(source: &mut File, owner_root: &Path, bytes: u64) -> InputResult<File> {
    let (root, uid) = protected_root(owner_root)?;
    let mut own = OwnedCopy::create(&root, uid)?;
    let mut writer = own.writer(uid)?;
    copy_exact(source, &mut writer, bytes)?;
    writer.sync_all().map_err(|e| phase_error(IoPhase::Sync, e))?;
    writer.set_permissions(Permissions::from_mode(0o400)).map_err(|e| phase_error(IoPhase::Seal, e))?;
    let reader = checked_reader(&own, bytes)?;
    drop(writer);
    own.detach()?;
    check_detached(&reader)?;
    Ok(reader)
}

#[cfg(target_os = "macos")]
fn check_detached(reader: &File) -> InputResult<()> {
    if reader.metadata().map_err(|e| phase_error(IoPhase::DetachedMetadata, e))?.nlink() != 0 {
        return Err(input_failure(LoadPhase::ReaderDetached, InputBindingError::Metadata));
    }
    Ok(())
}
