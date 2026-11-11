//! Explicitly opted-in, single-operator plaintext history. No payload logging.
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

pub(crate) struct Store {
    directory: PathBuf,
    directory_handle: File,
    _lock: File,
    failed: AtomicBool,
}

const SNAPSHOT: &str = "history-v1.json";
const STAGE: &str = "history-v1.pending";
pub(crate) const MAX_SNAPSHOT_BYTES: u64 = 129 * 1024 * 1024;

impl Store {
    #[cfg(unix)]
    pub(crate) fn open(directory: &Path) -> Result<Self, &'static str> {
        let directory = prepare_directory(directory)?;
        let lock = lock_directory(&directory)?;
        let store = Self {
            directory_handle: File::open(&directory)
                .map_err(|_| "cannot open history directory")?,
            directory,
            _lock: lock,
            failed: AtomicBool::new(false),
        };
        store.clean_stage()?;
        // Persist creation of the private directory before acknowledging any data.
        File::open(
            store
                .directory
                .parent()
                .ok_or("history directory has no parent")?,
        )
        .and_then(|f| f.sync_all())
        .map_err(|_| "cannot flush history parent directory")?;
        Ok(store)
    }

    /// The only disposable file is our unpublished stage, after taking the lock.
    #[cfg(unix)]
    fn clean_stage(&self) -> Result<(), &'static str> {
        let stage = self.directory.join(STAGE);
        match fs::symlink_metadata(&stage) {
            Ok(_) => {
                drop(open_private(&stage)?);
                fs::remove_file(stage).map_err(|_| "cannot clean interrupted history stage")?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(_) => return Err("cannot inspect history stage"),
        }
        Ok(())
    }

    #[cfg(not(unix))]
    pub(crate) fn open(_: &Path) -> Result<Self, &'static str> {
        Err("durable response history currently requires Unix private-file semantics")
    }

    pub(crate) fn read(&self) -> Result<Option<Vec<u8>>, &'static str> {
        let path = self.directory.join(SNAPSHOT);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err("cannot inspect history snapshot"),
            Ok(_) => (),
        }
        let file = open_private(&path)?;
        if file
            .metadata()
            .map_err(|_| "cannot inspect history snapshot")?
            .len()
            > MAX_SNAPSHOT_BYTES
        {
            return Err("history snapshot exceeds size limit");
        }
        let mut bytes = Vec::new();
        file.take(MAX_SNAPSHOT_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "cannot read history snapshot")?;
        if bytes.len() as u64 > MAX_SNAPSHOT_BYTES {
            return Err("history snapshot exceeds size limit");
        }
        Ok(Some(bytes))
    }

    pub(crate) fn write(&self, bytes: &[u8]) -> Result<(), &'static str> {
        if self.failed.load(Ordering::Acquire) {
            return Err("history storage failed; restart after repairing storage");
        }
        if bytes.len() as u64 > MAX_SNAPSHOT_BYTES {
            return Err("history snapshot exceeds size limit");
        }
        let result = self.publish(bytes);
        if result.is_err() {
            // A directory fsync failure after rename has an uncertain durability
            // outcome. Never permit subsequent commits to overwrite that outcome.
            self.failed.store(true, Ordering::Release);
        }
        result
    }

    fn publish(&self, bytes: &[u8]) -> Result<(), &'static str> {
        #[cfg(unix)]
        self.check_directory_identity()?;
        let path = self.directory.join(SNAPSHOT);
        if fs::symlink_metadata(&path).is_ok() {
            drop(open_private(&path)?);
        }
        let stage = self.directory.join(STAGE);
        let mut file = create_stage(&stage)?;
        let result = self.write_stage(&mut file, bytes, &stage, &path);
        if result.is_err() {
            let _ = fs::remove_file(stage);
        }
        result
    }

    #[cfg(unix)]
    fn check_directory_identity(&self) -> Result<(), &'static str> {
        use std::os::unix::fs::MetadataExt;
        let current =
            fs::symlink_metadata(&self.directory).map_err(|_| "history directory disappeared")?;
        let original = self
            .directory_handle
            .metadata()
            .map_err(|_| "cannot inspect history directory")?;
        if current.dev() != original.dev()
            || current.ino() != original.ino()
            || !current.is_dir()
            || current.mode() & 0o777 != 0o700
            || current.uid() != unsafe { libc::geteuid() }
        {
            return Err("history directory identity or private permissions changed");
        }
        Ok(())
    }

    /// Writes and syncs the staged snapshot, renames it over `path` and syncs the directory.
    fn write_stage(
        &self,
        file: &mut File,
        bytes: &[u8],
        stage: &Path,
        path: &Path,
    ) -> Result<(), &'static str> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|_| "cannot set private history snapshot permissions")?;
            private_file(file)?;
        }
        file.write_all(bytes)
            .and_then(|_| file.sync_all())
            .map_err(|_| "cannot flush response history snapshot")?;
        fs::rename(stage, path).map_err(|_| "cannot publish response history snapshot")?;
        self.directory_handle
            .sync_all()
            .map_err(|_| "history commit durability uncertain; restart and inspect storage")?;
        Ok(())
    }
}

fn create_stage(stage: &Path) -> Result<File, &'static str> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    options
        .open(stage)
        .map_err(|_| "cannot stage response history snapshot")
}

/// Creates (if absent) and validates the private history directory; returns its canonical path.
#[cfg(unix)]
fn prepare_directory(directory: &Path) -> Result<PathBuf, &'static str> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    if !directory.is_absolute() || directory.file_name().is_none() {
        return Err("response_history_dir must be an absolute non-root path");
    }
    match fs::DirBuilder::new().mode(0o700).create(directory) {
        Ok(()) => (),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
        Err(_) => {
            return Err("cannot create private response history directory; parent must exist");
        }
    }
    let metadata =
        fs::symlink_metadata(directory).map_err(|_| "cannot inspect history directory")?;
    if !metadata.is_dir()
        || metadata.file_type().is_symlink()
        || metadata.uid() != unsafe { libc::geteuid() }
        || metadata.mode() & 0o777 != 0o700
    {
        return Err("history directory must be owned by this user with mode 0700, not a symlink");
    }
    directory
        .canonicalize()
        .map_err(|_| "cannot resolve history directory")
}

#[cfg(unix)]
fn lock_directory(directory: &Path) -> Result<File, &'static str> {
    use std::os::unix::fs::OpenOptionsExt;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(directory.join("history.lock"))
        .map_err(|_| "cannot open history lock")?;
    private_file(&lock)?;
    lock.try_lock()
        .map_err(|_| "response history is already in use or cannot be locked")?;
    Ok(lock)
}

#[cfg(unix)]
fn private_file(file: &File) -> Result<(), &'static str> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata().map_err(|_| "cannot inspect history file")?;
    if !meta.is_file()
        || meta.uid() != unsafe { libc::geteuid() }
        || meta.mode() & 0o777 != 0o600
        || meta.nlink() != 1
    {
        return Err(
            "history files must be private owned regular files with mode 0600 and one link",
        );
    }
    Ok(())
}

fn open_private(path: &Path) -> Result<File, &'static str> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .map_err(|_| "cannot open private history file")?;
    #[cfg(unix)]
    private_file(&file)?;
    Ok(file)
}
