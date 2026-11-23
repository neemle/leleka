//! Verification stamps: "this exact file already matched this pinned digest".
//!
//! A restart that hashes 140 GB again to learn what it learned an hour ago is the largest avoidable cost of a
//! cold start. A stamp records, after a *full* verification, the identity of the verified file:
//! `(device, inode, size, mtime, ctime)` of the opened descriptor, and the digest it matched. A later start
//! that opens the same file and finds the same identity may skip the hash. Fail closed, always:
//!
//! * any difference in any field, a missing, unreadable, malformed or unexpectedly shaped stamp, or a stamp
//!   directory that is not private (owned by this user, no group/other write) means "hash it fully";
//! * `ctime` changes on every write, truncate, chmod, chown and rename and cannot be set from user space, so
//!   rewriting the file (even restoring its `mtime`) invalidates the stamp;
//! * the stamp is recorded only if the identity before and after the full hash is the same file in the same state;
//! * a stamp never replaces the digest pin: it is keyed by the pinned digest and the kind of file.
//!
//! What a stamp does not defend against: someone who can write both the stamp directory and the model file and
//! forge the identity fields. That actor already owns the service account, which also owns the archive the engine
//! maps; the stamp directory is created 0700 by the same account.
use std::{
    fmt::Write as _,
    fs::{self, File, Metadata},
    io::{self, Write},
    path::{Path, PathBuf},
};

const MAGIC: &str = "leleka-verify-stamp v1";

/// What identifies a file's contents for a stamp.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileIdentity {
    pub device: u64,
    pub inode: u64,
    pub size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

impl FileIdentity {
    /// `None` on platforms without the needed fields: no stamps there.
    #[cfg(unix)]
    pub fn of(metadata: &Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        // An unlinked file (a sealed memfd) has no identity worth trusting across starts.
        if !metadata.is_file() || metadata.nlink() == 0 {
            return None;
        }
        Some(Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            size: metadata.size(),
            mtime_ns: i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec()),
            ctime_ns: i128::from(metadata.ctime()) * 1_000_000_000 + i128::from(metadata.ctime_nsec()),
        })
    }

    #[cfg(not(unix))]
    pub fn of(_metadata: &Metadata) -> Option<Self> {
        None
    }
}

/// How a start vouches for the files it verifies: the stamp directory (`leleka-inference --verify-stamps DIR`) and the
/// parent's attestation of the sealed archive (`--kar-attested-by-stamp`). The operator binary builds it from its
/// flags once and hands it to the loaders with the sources; `Default` vouches for nothing, so every file is hashed in
/// full.
#[derive(Clone, Debug, Default)]
pub struct VerifyPolicy {
    stamps: Option<VerifyStamps>,
    archive_attested: bool,
}

impl VerifyPolicy {
    /// `archive_attested`: the parent process (`leleka run`) copied the sealed archive from a file whose stamp
    /// (device, inode, size, mtime, ctime of the source, kind `kar-source`) matched, and checked that the source did
    /// not change while it was copied. An unlinked sealed memfd has no identity of its own, so the engine takes the
    /// parent's word for the content instead of hashing 55 GB again. Never set by default.
    pub fn new(stamps: Option<VerifyStamps>, archive_attested: bool) -> Self {
        Self { stamps, archive_attested }
    }

    /// The stamps that may stand in for a full hash; `None`: nothing is ever skipped.
    pub fn stamps(&self) -> Option<&VerifyStamps> {
        self.stamps.as_ref()
    }

    pub fn archive_attested(&self) -> bool {
        self.archive_attested
    }
}

/// SHA-256 of a whole file, read ahead by a second thread while the first hashes.
pub fn sha256_of_file(file: &File) -> io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let size = file.metadata()?.len();
    let digest = crate::readahead::with_read_ahead(file, 0, size, 1, |mut receivers| -> io::Result<Sha256> {
        let receiver = receivers.remove(0);
        let mut digest = Sha256::new();
        for item in receiver {
            digest.update(&item?[..]);
        }
        Ok(digest)
    })?;
    Ok(digest.finalize().into())
}

/// A directory of stamps, one small file per (kind, pinned digest).
#[derive(Clone, Debug)]
pub struct VerifyStamps {
    dir: PathBuf,
    /// Ignore existing stamps (verify fully) but still record the result: `leleka verify`.
    rehash: bool,
}

fn hex(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

impl VerifyStamps {
    pub fn new(dir: impl Into<PathBuf>, rehash: bool) -> Self {
        Self { dir: dir.into(), rehash }
    }

    fn path(&self, kind: &str, digest: &[u8; 32]) -> PathBuf {
        self.dir.join(format!("{kind}-{}.stamp", &hex(digest)[..16]))
    }

    fn line(kind: &str, digest: &[u8; 32], id: &FileIdentity) -> String {
        format!(
            "{MAGIC} kind={kind} sha256={} dev={} ino={} size={} mtime_ns={} ctime_ns={}\n",
            hex(digest),
            id.device,
            id.inode,
            id.size,
            id.mtime_ns,
            id.ctime_ns
        )
    }

    /// The stamp directory must be ours and closed to others, or no stamp is believed or written.
    #[cfg(unix)]
    fn private(&self) -> bool {
        use std::os::unix::fs::MetadataExt;
        let Ok(dir) = fs::symlink_metadata(&self.dir) else { return false };
        if !dir.is_dir() || dir.mode() & 0o022 != 0 {
            return false;
        }
        // The effective user owns /proc/self.
        fs::metadata("/proc/self").map(|me| me.uid() == dir.uid()).unwrap_or(false)
    }

    #[cfg(not(unix))]
    fn private(&self) -> bool {
        false
    }

    /// True only if a stamp for exactly this kind, pinned digest and file identity exists.
    pub fn trusts(&self, kind: &str, digest: &[u8; 32], id: &FileIdentity) -> bool {
        if self.rehash || !self.private() {
            return false;
        }
        let path = self.path(kind, digest);
        let Ok(meta) = fs::symlink_metadata(&path) else { return false };
        if !meta.is_file() || meta.len() > 1024 {
            return false;
        }
        fs::read_to_string(&path).is_ok_and(|text| text == Self::line(kind, digest, id))
    }

    /// Record a full verification of the file now described by `id`. Best effort: a failure only costs the
    /// next start a full hash.
    pub fn record(&self, kind: &str, digest: &[u8; 32], id: &FileIdentity) -> io::Result<()> {
        if !self.private() {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "stamp directory is not private"));
        }
        let path = self.path(kind, digest);
        let mut temp = path.clone().into_os_string();
        temp.push(format!(".tmp{}", std::process::id()));
        let temp = PathBuf::from(temp);
        {
            let mut options = fs::OpenOptions::new();
            options.create(true).truncate(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file: File = options.open(&temp)?;
            file.write_all(Self::line(kind, digest, id).as_bytes())?;
            file.sync_all()?;
        }
        fs::rename(temp, path)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn setup(name: &str) -> (PathBuf, PathBuf, VerifyStamps) {
        let root = std::env::temp_dir().join(format!("leleka-stamp-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("stamps")).unwrap();
        fs::set_permissions(root.join("stamps"), fs::Permissions::from_mode(0o700)).unwrap();
        let file = root.join("shard.gguf");
        fs::write(&file, b"contents").unwrap();
        let stamps = VerifyStamps::new(root.join("stamps"), false);
        (root, file, stamps)
    }

    fn identity(path: &Path) -> FileIdentity {
        FileIdentity::of(&fs::metadata(path).unwrap()).unwrap()
    }

    #[test]
    fn a_recorded_file_is_trusted_until_anything_about_it_changes() {
        let (root, file, stamps) = setup("roundtrip");
        let digest = [7u8; 32];
        let before = identity(&file);
        assert!(!stamps.trusts("gguf", &digest, &before), "no stamp yet");
        stamps.record("gguf", &digest, &before).unwrap();
        assert!(stamps.trusts("gguf", &digest, &before));
        // another digest or another kind is another stamp
        assert!(!stamps.trusts("gguf", &[8u8; 32], &before));
        assert!(!stamps.trusts("kar", &digest, &before));
        // a rewrite of the same length changes ctime (and usually mtime)
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&file, b"CONTENTS").unwrap();
        let after = identity(&file);
        assert_ne!(before, after);
        assert!(!stamps.trusts("gguf", &digest, &after));
        // restoring the old mtime does not restore the old ctime
        let handle = fs::OpenOptions::new().write(true).open(&file).unwrap();
        handle
            .set_modified(
                std::time::UNIX_EPOCH + std::time::Duration::from_nanos(u64::try_from(before.mtime_ns).unwrap()),
            )
            .unwrap();
        let restored = identity(&file);
        assert_eq!(restored.mtime_ns, before.mtime_ns);
        assert!(!stamps.trusts("gguf", &digest, &restored), "ctime must still differ");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn damaged_or_misshapen_stamps_and_open_directories_are_not_believed() {
        let (root, file, stamps) = setup("damaged");
        let digest = [1u8; 32];
        let id = identity(&file);
        stamps.record("gguf", &digest, &id).unwrap();
        let stamp = stamps.path("gguf", &digest);
        let good = fs::read_to_string(&stamp).unwrap();
        for bad in [
            good.replace("size=8", "size=9"),
            good.trim_end().to_owned(),
            format!("{good}{good}"),
            good.replace("v1", "v2"),
            String::new(),
        ] {
            fs::write(&stamp, bad).unwrap();
            assert!(!stamps.trusts("gguf", &digest, &id));
        }
        fs::write(&stamp, &good).unwrap();
        assert!(stamps.trusts("gguf", &digest, &id));
        // a group/other-writable directory voids every stamp
        fs::set_permissions(stamps.dir(), fs::Permissions::from_mode(0o770)).unwrap();
        assert!(!stamps.trusts("gguf", &digest, &id));
        assert!(stamps.record("gguf", &digest, &id).is_err());
        fs::set_permissions(stamps.dir(), fs::Permissions::from_mode(0o700)).unwrap();
        // a symlinked stamp is not a regular file
        fs::remove_file(&stamp).unwrap();
        std::os::unix::fs::symlink(root.join("shard.gguf"), &stamp).unwrap();
        assert!(!stamps.trusts("gguf", &digest, &id));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rehash_ignores_existing_stamps_but_still_records() {
        let (root, file, stamps) = setup("rehash");
        let digest = [3u8; 32];
        let id = identity(&file);
        stamps.record("gguf", &digest, &id).unwrap();
        let rehash = VerifyStamps::new(stamps.dir(), true);
        assert!(!rehash.trusts("gguf", &digest, &id));
        rehash.record("gguf", &digest, &id).unwrap();
        assert!(stamps.trusts("gguf", &digest, &id));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_default_policy_vouches_for_nothing() {
        let policy = VerifyPolicy::default();
        assert!(policy.stamps().is_none());
        assert!(!policy.archive_attested());
        let (root, _file, stamps) = setup("policy");
        let policy = VerifyPolicy::new(Some(stamps), true);
        assert_eq!(policy.stamps().map(VerifyStamps::dir), Some(root.join("stamps").as_path()));
        assert!(policy.archive_attested());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_missing_directory_means_no_stamps() {
        let stamps = VerifyStamps::new("/nonexistent/leleka/stamps", false);
        let id = FileIdentity { device: 1, inode: 2, size: 3, mtime_ns: 4, ctime_ns: 5 };
        assert!(!stamps.trusts("gguf", &[0u8; 32], &id));
        assert!(stamps.record("gguf", &[0u8; 32], &id).is_err());
    }
}
