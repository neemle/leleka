//! Methods of `OwnedCopy`: `create`, `writer`, `owns_directory`, `owns_file` and 1 more.
//! Implements `Drop for OwnedCopy`. Functions: `inode`, `regular`, `root`, `copy_exact` and 8 more.

use super::{
    BindingIdentity, DENSE_BYTES, DESCRIPTORS, Dense, Descriptor, EXPERT_BLOB, EXPERT_BYTES, FILE_PINS, File,
    INDEX_BYTES, INDEX_LIMIT, InputBindingError, InputResult, MAX_READ, MAX_ROWS, ModelBinding, MtpExpertMatrix,
    MtpExpertRef, MtpIndex, MtpKind, MtpRole, MtpRows, MtpWeights, Path, read_exact_range, read_expert_rows,
};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::{
    fs::{self, DirBuilder, OpenOptions, Permissions},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
const SCRATCH: usize = 8 * 1024 * 1024;
#[cfg(target_os = "linux")]
const FLAGS: i32 = 0x20000 | 0x800; // O_NOFOLLOW | O_NONBLOCK
#[cfg(target_os = "macos")]
const FLAGS: i32 = 0x100 | 0x4;
static SERIAL: AtomicU64 = AtomicU64::new(0);
type Inode = (u64, u64);
fn inode(m: &fs::Metadata) -> Inode {
    (m.dev(), m.ino())
}
fn regular(path: &Path, bytes: u64) -> InputResult<File> {
    let file = OpenOptions::new().read(true).custom_flags(FLAGS).open(path).map_err(|_| InputBindingError::Read)?;
    let m = file.metadata().map_err(|_| InputBindingError::Read)?;
    if !m.is_file() || m.len() != bytes {
        return Err(InputBindingError::Metadata);
    }
    Ok(file)
}
fn root(path: &Path) -> InputResult<(PathBuf, u32)> {
    let m = fs::symlink_metadata(path).map_err(|_| InputBindingError::Read)?;
    if !m.is_dir() || m.file_type().is_symlink() || m.mode() & 0o7777 != 0o700 {
        return Err(InputBindingError::Metadata);
    }
    let canonical = path.canonicalize().map_err(|_| InputBindingError::Read)?;
    if inode(&m) != inode(&fs::metadata(&canonical).map_err(|_| InputBindingError::Read)?) {
        return Err(InputBindingError::Metadata);
    }
    Ok((canonical, m.uid()))
}
struct OwnedCopy {
    directory: PathBuf,
    path: PathBuf,
    directory_inode: Inode,
    file_inode: Option<Inode>,
}
impl OwnedCopy {
    fn create(root: &Path, uid: u32) -> InputResult<Self> {
        for _ in 0..128 {
            let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
            let directory = root.join(format!(".leleka-mtp-{}-{serial}", std::process::id()));
            match DirBuilder::new().mode(0o700).create(&directory) {
                Ok(()) => {
                    let m = fs::symlink_metadata(&directory).map_err(|_| InputBindingError::Read)?;
                    let own = Self {
                        path: directory.join("weights"),
                        directory,
                        directory_inode: inode(&m),
                        file_inode: None,
                    };
                    if !m.is_dir() || m.uid() != uid || m.mode() & 0o7777 != 0o700 {
                        return Err(InputBindingError::Metadata);
                    }
                    return Ok(own);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Err(InputBindingError::Read),
            }
        }
        Err(InputBindingError::Busy)
    }
    fn writer(&mut self, uid: u32) -> InputResult<File> {
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(FLAGS)
            .open(&self.path)
            .map_err(|_| InputBindingError::Read)?;
        let m = f.metadata().map_err(|_| InputBindingError::Read)?;
        self.file_inode = Some(inode(&m));
        if !m.is_file() || m.uid() != uid || m.nlink() != 1 || m.mode() & 0o7777 != 0o600 {
            return Err(InputBindingError::Metadata);
        }
        Ok(f)
    }
    fn owns_directory(&self) -> bool {
        fs::symlink_metadata(&self.directory).is_ok_and(|m| m.is_dir() && inode(&m) == self.directory_inode)
    }
    fn owns_file(&self) -> bool {
        fs::symlink_metadata(&self.path).is_ok_and(|m| m.is_file() && Some(inode(&m)) == self.file_inode)
    }
    fn detach(&mut self) -> InputResult<()> {
        if !self.owns_directory() || !self.owns_file() {
            return Err(InputBindingError::Metadata);
        }
        fs::remove_file(&self.path).map_err(|_| InputBindingError::Read)?;
        self.file_inode = None;
        fs::remove_dir(&self.directory).map_err(|_| InputBindingError::Read)
    }
}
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
fn copy_exact<R: Read, W: Write>(source: &mut R, destination: &mut W, bytes: u64) -> InputResult<()> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(SCRATCH).map_err(|_| InputBindingError::Allocation)?;
    buffer.resize(SCRATCH, 0);
    let mut remaining = bytes;
    while remaining != 0 {
        let n = remaining.min(SCRATCH as u64) as usize;
        source.read_exact(&mut buffer[..n]).map_err(|_| InputBindingError::Read)?;
        destination.write_all(&buffer[..n]).map_err(|_| InputBindingError::Read)?;
        remaining -= n as u64;
    }
    if source.read(&mut buffer[..1]).map_err(|_| InputBindingError::Read)? != 0 {
        return Err(InputBindingError::Range);
    }
    Ok(())
}
fn freeze(source: &mut File, owner_root: &Path, bytes: u64) -> InputResult<File> {
    let (root, uid) = root(owner_root)?;
    let mut own = OwnedCopy::create(&root, uid)?;
    let mut writer = own.writer(uid)?;
    copy_exact(source, &mut writer, bytes)?;
    seal_copy(&writer)?;
    let reader = regular(&own.path, bytes)?;
    check_sealed_reader(&reader, &own)?;
    drop(writer);
    own.detach()?;
    check_detached(&reader)?;
    Ok(reader)
}
/// The copy reaches the disk and becomes read-only for its owner.
fn seal_copy(writer: &File) -> InputResult<()> {
    writer.sync_all().map_err(|_| InputBindingError::Read)?;
    writer.set_permissions(Permissions::from_mode(0o400)).map_err(|_| InputBindingError::Read)?;
    Ok(())
}
/// The reopened copy is the inode this owner created: read-only and linked exactly once.
fn check_sealed_reader(reader: &File, own: &OwnedCopy) -> InputResult<()> {
    let m = reader.metadata().map_err(|_| InputBindingError::Read)?;
    if Some(inode(&m)) != own.file_inode || m.mode() & 0o7777 != 0o400 || m.nlink() != 1 {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}
/// No name refers to the copy any more.
fn check_detached(reader: &File) -> InputResult<()> {
    if reader.metadata().map_err(|_| InputBindingError::Read)?.nlink() != 0 {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}
pub(super) fn freeze_file(source: &Path, owner_root: &Path, pin: (&str, u64, &str)) -> InputResult<File> {
    let directory = fs::symlink_metadata(source).map_err(|_| InputBindingError::Read)?;
    if !directory.is_dir() || directory.file_type().is_symlink() {
        return Err(InputBindingError::Metadata);
    }
    let mut original = regular(&source.join(pin.0), pin.1)?;
    let mut frozen = freeze(&mut original, owner_root, pin.1)?;
    verify(&mut frozen, pin.1, pin.2)?;
    Ok(frozen)
}
fn verify(file: &mut File, bytes: u64, pin: &str) -> InputResult<()> {
    use std::io::{Seek, SeekFrom};
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(SCRATCH).map_err(|_| InputBindingError::Allocation)?;
    buffer.resize(SCRATCH, 0);
    file.seek(SeekFrom::Start(0)).map_err(|_| InputBindingError::Read)?;
    let actual = hash_exact(file, bytes, &mut buffer)?;
    let expected = decode_pin(pin)?;
    if actual != expected {
        return Err(InputBindingError::Metadata);
    }
    file.seek(SeekFrom::Start(0)).map_err(|_| InputBindingError::Read)?;
    Ok(())
}
fn hash_exact(file: &mut File, bytes: u64, buffer: &mut [u8]) -> InputResult<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut remaining = bytes;
    while remaining != 0 {
        let n = remaining.min(SCRATCH as u64) as usize;
        file.read_exact(&mut buffer[..n]).map_err(|_| InputBindingError::Read)?;
        hasher.update(&buffer[..n]);
        remaining -= n as u64;
    }
    if file.read(&mut buffer[..1]).map_err(|_| InputBindingError::Read)? != 0 {
        return Err(InputBindingError::Range);
    }
    Ok(hasher.finalize().into())
}
fn decode_pin(pin: &str) -> InputResult<[u8; 32]> {
    let mut expected = [0u8; 32];
    if pin.len() != 64 {
        return Err(InputBindingError::Metadata);
    }
    for (i, byte) in expected.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&pin[i * 2..i * 2 + 2], 16).map_err(|_| InputBindingError::Metadata)?;
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Seek, SeekFrom};
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/stra169-mtp-binder");
            fs::create_dir_all(&parent).unwrap();
            loop {
                let root =
                    parent.join(format!("tiny-{}-{}", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)));
                match DirBuilder::new().mode(0o700).create(&root) {
                    Ok(()) => return Self(root),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("fixture: {e}"),
                }
            }
        }
        fn source(&self) -> File {
            fs::write(self.0.join("source"), b"abc").unwrap();
            regular(&self.0.join("source"), 3).unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    #[test]
    fn frozen_same_fd_hash_owner_and_source_independence() {
        let f = Fixture::new();
        let mut source = f.source();
        let original = inode(&source.metadata().unwrap());
        let mut frozen = freeze(&mut source, &f.0, 3).unwrap();
        assert_ne!(inode(&frozen.metadata().unwrap()), original);
        assert_eq!(frozen.metadata().unwrap().nlink(), 0);
        assert_eq!(frozen.metadata().unwrap().mode() & 0o7777, 0o400);
        assert!((&frozen).write_all(b"replace").is_err());
        fs::write(f.0.join("source"), b"new").unwrap();
        assert_eq!(read_exact_range(&frozen, 0, 3).unwrap(), b"abc");
        verify(&mut frozen, 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad").unwrap();
        assert_eq!(verify(&mut frozen, 3, &"0".repeat(64)), Err(InputBindingError::Metadata));
        assert_eq!(fs::read_dir(&f.0).unwrap().count(), 1);
    }
    #[test]
    fn copy_short_extra_write_failures_leave_no_owners() {
        let f = Fixture::new();
        for bytes in [2, 4] {
            let mut source = f.source();
            assert!(freeze(&mut source, &f.0, bytes).is_err());
            assert_eq!(fs::read_dir(&f.0).unwrap().count(), 1);
        }
        assert!(copy_exact(&mut Cursor::new(b"abc"), &mut &mut [0u8; 1][..], 3).is_err());
    }
    #[test]
    fn symlink_length_root_permission_and_hash_fail_closed() {
        use std::os::unix::fs::symlink;
        let f = Fixture::new();
        drop(f.source());
        symlink(f.0.join("source"), f.0.join("link")).unwrap();
        assert!(regular(&f.0.join("link"), 3).is_err());
        assert!(regular(&f.0, 3).is_err());
        assert!(regular(&f.0.join("source"), 4).is_err());
        symlink(&f.0, f.0.join("root-link")).unwrap();
        assert!(root(&f.0.join("root-link")).is_err());
        assert!(freeze_file(&f.0, &f.0, ("source", 3, &"0".repeat(64))).is_err());
        assert_eq!(fs::read_dir(&f.0).unwrap().count(), 3);
        fs::set_permissions(&f.0, Permissions::from_mode(0o755)).unwrap();
        assert!(root(&f.0).is_err());
    }
    #[test]
    fn failed_cleanup_or_replaced_inode_never_deletes_unowned_file() {
        let f = Fixture::new();
        let uid = fs::metadata(&f.0).unwrap().uid();
        let mut own = OwnedCopy::create(&f.0, uid).unwrap();
        drop(own.writer(uid).unwrap());
        let sentinel = own.directory.join("sentinel");
        fs::write(&sentinel, b"keep").unwrap();
        assert_eq!(own.detach(), Err(InputBindingError::Read));
        drop(own);
        assert_eq!(fs::read(&sentinel).unwrap(), b"keep");
        let mut own = OwnedCopy::create(&f.0, uid).unwrap();
        let mut writer = own.writer(uid).unwrap();
        writer.write_all(b"old").unwrap();
        writer.seek(SeekFrom::Start(0)).unwrap();
        let replaced = own.path.clone();
        fs::remove_file(&replaced).unwrap();
        fs::write(&replaced, b"keep").unwrap();
        assert_eq!(own.detach(), Err(InputBindingError::Metadata));
        drop(writer);
        drop(own);
        assert_eq!(fs::read(replaced).unwrap(), b"keep");
    }
    /// matrix, row, code offset, scale offset, blocks, fill value
    type PlaneCase = (MtpExpertMatrix, usize, u64, u64, usize, u8);

    const PLANE_CASES: [PlaneCase; 5] = [
        (MtpExpertMatrix::Gate, 0, 0u64, 1_228_800u64, 40, 11u8),
        (MtpExpertMatrix::Up, 0, 640, 1_228_880, 40, 22),
        (MtpExpertMatrix::Gate, 639, 817_920, 1_331_040, 40, 33),
        (MtpExpertMatrix::Up, 639, 818_560, 1_331_120, 40, 44),
        (MtpExpertMatrix::Down, 2559, 1_228_640, 1_382_380, 10, 55),
    ];

    fn write_planes(file: &File) {
        use std::os::unix::fs::FileExt;
        for expert in 0..2u32 {
            let base = u64::from(expert) * EXPERT_BLOB;
            for &(_, _, code, scale, blocks, value) in &PLANE_CASES {
                file.write_all_at(&vec![value + expert as u8; blocks * 16], base + code).unwrap();
                file.write_all_at(&[0, 0x3c].repeat(blocks), base + scale).unwrap();
            }
        }
    }

    fn assert_plane_rows_selected(file: &File) {
        for expert in 0..2 {
            for &(matrix, row, _, _, blocks, value) in &PLANE_CASES {
                let result = read_expert_rows(file, expert, matrix, row, 1).unwrap();
                let mut one = vec![0, 0x3c];
                one.extend(vec![value + expert as u8; 16]);
                assert_eq!(result.bytes(), one.repeat(blocks));
                assert_eq!(result.kind(), MtpKind::Q2_0);
                assert_eq!(result.rows(), 1);
            }
        }
    }

    #[test]
    fn real_plane_reader_selects_expert_gate_up_down_and_last_rows() {
        // An unverified synthetic plane file tests layout only; it never
        // becomes MtpWeights or a serving capability.
        let f = Fixture::new();
        let file = OpenOptions::new().read(true).write(true).create_new(true).open(f.0.join("planes")).unwrap();
        file.set_len(2 * EXPERT_BLOB).unwrap();
        write_planes(&file);
        assert_plane_rows_selected(&file);
        assert!(read_expert_rows(&file, 512, MtpExpertMatrix::Gate, 0, 1).is_err());
        assert!(read_expert_rows(&file, 0, MtpExpertMatrix::Gate, 640, 1).is_err());
        assert!(read_expert_rows(&file, 0, MtpExpertMatrix::Down, 2560, 1).is_err());
    }
}
