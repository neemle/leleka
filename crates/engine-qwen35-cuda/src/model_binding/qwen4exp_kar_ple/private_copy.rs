//! Moved out of the parent file by STRA-338 (same module path as before).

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

#[cfg(target_os = "macos")]
struct OwnedCopy {
    directory: PathBuf,
    path: PathBuf,
    directory_inode: Inode,
    file_inode: Option<Inode>,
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

mod inode_fn;
#[allow(unused_imports)]
use inode_fn::inode;
#[allow(unused_imports)]
use inode_fn::diagnostic;
#[allow(unused_imports)]
use inode_fn::report_io;
#[allow(unused_imports)]
use inode_fn::phase_error;
#[allow(unused_imports)]
pub(super) use inode_fn::provenance_error;
#[allow(unused_imports)]
pub(super) use inode_fn::open_regular;
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
use inode_fn::protected_root;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
pub(super) use inode_fn::freeze;
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
pub(super) use inode_fn::freeze;
mod checked_reader_fn;
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
use checked_reader_fn::checked_reader;
#[allow(unused_imports)]
use checked_reader_fn::copy_exact;
#[allow(unused_imports)]
use checked_reader_fn::copy_exact_reporting;
