use super::{Path, USAGE};
use std::{
    ffi::CString,
    fs::{File, OpenOptions},
    io::{Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
};

fn random() -> Result<[u8; 32], String> {
    let mut bytes = [0u8; 32];
    let mut offset = 0;
    while offset < bytes.len() {
        // Linux OS CSPRNG; no clock/PID/user-provided seed or fallback.
        let n = unsafe {
            libc::getrandom(bytes[offset..].as_mut_ptr().cast(), bytes.len() - offset, 0)
        };
        if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        if n <= 0 {
            return Err("OS random source failed; key not created".into());
        }
        offset += n as usize;
    }
    Ok(bytes)
}

/// The key file opened without following a link; `None` when it does not exist.
fn open_existing(directory: &File, name: &CString) -> Result<Option<File>, String> {
    let fd = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if fd >= 0 {
        return Ok(Some(unsafe { File::from_raw_fd(fd) }));
    }
    if std::io::Error::last_os_error().kind() == std::io::ErrorKind::NotFound {
        Ok(None)
    } else {
        Err("cannot open existing key safely; no replacement performed".into())
    }
}

fn existing(directory: &File, name: &CString) -> Result<bool, String> {
    let Some(file) = open_existing(directory, name)? else {
        return Ok(false);
    };
    let m = file.metadata().map_err(|_| "cannot inspect existing key")?;
    if !m.is_file() || m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
        return Err(
            "existing key must be an owned private regular file; no replacement performed".into(),
        );
    }
    let mut bytes = Vec::new();
    file.take(515)
        .read_to_end(&mut bytes)
        .map_err(|_| "cannot read existing key")?;
    crate::auth::parse_token(&bytes)
        .map_err(|_| "existing key is invalid; no replacement performed")?;
    Ok(true)
}

struct Temporary<'a> {
    directory: &'a File,
    name: CString,
}
impl Drop for Temporary<'_> {
    fn drop(&mut self) {
        unsafe {
            libc::unlinkat(self.directory.as_raw_fd(), self.name.as_ptr(), 0);
        }
    }
}

fn open_private_parent(path: &Path) -> Result<File, String> {
    let directory = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path.parent().ok_or(USAGE)?)
        .map_err(|_| "key parent must be an existing private directory, not a symlink")?;
    let m = directory
        .metadata()
        .map_err(|_| "cannot inspect key parent")?;
    if m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
        return Err(
            "key parent must be owned and private (mode 700); no permissions changed".into(),
        );
    }
    Ok(directory)
}

/// The private temporary inode next to the target, and the guard that unlinks its name again.
fn create_temporary(directory: &File) -> Result<(Temporary<'_>, File), String> {
    let temporary = CString::new(format!(".strata-key-{}", hex::encode(random()?))).unwrap();
    let fd = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            temporary.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        )
    };
    if fd < 0 {
        return Err("cannot create private temporary key; no replacement performed".into());
    }
    let guard = Temporary {
        directory,
        name: temporary,
    };
    let file = unsafe { File::from_raw_fd(fd) };
    // Only the newly created temporary inode; never change existing keys.
    if unsafe { libc::fchmod(file.as_raw_fd(), 0o600) } != 0 {
        return Err("cannot set private temporary key mode; target not published".into());
    }
    Ok((guard, file))
}

fn write_token(file: &mut File) -> Result<(), String> {
    let token = hex::encode(random()?);
    file.write_all(token.as_bytes())
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all())
        .map_err(|_| "private key write failed; target not published")?;
    Ok(())
}

/// Links the temporary name to the target; `true` when this call created the key.
fn publish(directory: &File, guard: &Temporary<'_>, name: &CString) -> Result<bool, String> {
    // linkat never replaces an existing target. Both names are scoped to the
    // opened directory, including when an ancestor path is renamed.
    let linked = unsafe {
        libc::linkat(
            directory.as_raw_fd(),
            guard.name.as_ptr(),
            directory.as_raw_fd(),
            name.as_ptr(),
            0,
        )
    };
    if linked == 0 {
        Ok(true)
    } else if std::io::Error::last_os_error().kind() == std::io::ErrorKind::AlreadyExists {
        if !existing(directory, name)? {
            return Err("concurrent key disappeared; retry init to reconcile".into());
        }
        Ok(false)
    } else {
        Err("cannot publish private key; no replacement performed".into())
    }
}

/// `true` when the key already exists and its directory is synchronized.
fn settle_existing(directory: &File, name: &CString) -> Result<bool, String> {
    if !existing(directory, name)? {
        return Ok(false);
    }
    directory
        .sync_all()
        .map_err(|_| "key exists but directory synchronization failed")?;
    Ok(true)
}

pub(super) fn init(path: &Path) -> Result<bool, String> {
    let directory = open_private_parent(path)?;
    let name = CString::new(path.file_name().ok_or(USAGE)?.as_bytes()).map_err(|_| USAGE)?;
    if settle_existing(&directory, &name)? {
        return Ok(false);
    }
    let (guard, mut file) = create_temporary(&directory)?;
    write_token(&mut file)?;
    let created = publish(&directory, &guard, &name)?;
    drop(file);
    drop(guard);
    directory.sync_all().map_err(
        |_| "key published but directory synchronization failed; retry init to reconcile",
    )?;
    Ok(created)
}
