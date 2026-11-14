//! New real Linux seal/FD gate; tiny metadata fixture, no CUDA/model capability.
#![cfg(target_os = "linux")]
use super::{
    BindingIdentity, File, InheritedKarArchive, InputBindingError, InputResult, KarError, KarPlePartProvenance,
    KarPleProfile, KarPleProfileSpec, PINNED_ARCHIVE_BYTES, PLE_ROWS, PROVENANCE_DIGEST, Path, PathBuf, RefCell,
    VerifiedKarPleArtifact,
};
#[cfg(target_os = "linux")]
use super::{open_sealed_archive_fd, verify_open_provenance};
use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, fcntl_get_seals, memfd_create};
use std::{
    fs::{self, DirBuilder, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt},
    },
    sync::atomic::{AtomicU64, Ordering},
};

const PAYLOAD: [u8; 8] = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];
// Independent offline SHA-256 of the literal bytes above, never candidate-derived.
const PAYLOAD_SHA: [u8; 32] = [
    0xae, 0xb7, 0x5d, 0x15, 0x14, 0xcb, 0xdb, 0x00, 0x1a, 0xf6, 0x5f, 0x88, 0x26, 0x55, 0x3d, 0xf8, 0xfe, 0x6b, 0x2e,
    0x11, 0xc6, 0x7f, 0xf3, 0xa5, 0x44, 0x35, 0xea, 0x40, 0x08, 0x94, 0xd7, 0xea,
];
static NEXT: AtomicU64 = AtomicU64::new(1);

fn required() -> SealFlags {
    SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL
}
fn memfd(bytes: &[u8], seals: SealFlags) -> File {
    let mut file =
        File::from(memfd_create("leleka-inherited-sdet", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING).unwrap());
    file.write_all(bytes).unwrap();
    if !seals.is_empty() {
        fcntl_add_seals(&file, seals).unwrap();
    }
    file
}
fn descriptor(file: &File) -> u32 {
    u32::try_from(file.as_raw_fd()).unwrap()
}

struct OwnFixture {
    directory: PathBuf,
    path: PathBuf,
}
impl OwnFixture {
    fn new() -> Self {
        let directory = std::env::temp_dir().join(format!(
            "leleka-inherited-sdet-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        DirBuilder::new().mode(0o700).create(&directory).unwrap();
        let path = directory.join("literal.bin");
        let mut file = OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(&path).unwrap();
        file.write_all(&PAYLOAD).unwrap();
        drop(file);
        Self { directory, path }
    }
}
impl Drop for OwnFixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(&self.directory);
    }
}

/// A sealed memfd opens as an independent owned handle that outlives the original description.
fn sealed_reader_survives_source() -> File {
    let mut source = memfd(&PAYLOAD, required());
    assert!(source.metadata().unwrap().is_file());
    assert_eq!(source.metadata().unwrap().len(), 8);
    assert_eq!(source.metadata().unwrap().nlink(), 0);
    source.seek(SeekFrom::Start(5)).unwrap();
    let mut reader = open_sealed_archive_fd(descriptor(&source), 8).unwrap();
    assert_ne!(reader.as_raw_fd(), source.as_raw_fd());
    assert_eq!(reader.stream_position().unwrap(), 0);
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).unwrap();
    assert_eq!(bytes, PAYLOAD);
    assert_eq!(source.stream_position().unwrap(), 5); // Genuine independent OFD.
    assert!(fcntl_get_seals(&reader).unwrap().contains(required()));
    // Each property is enforced by the actual kernel on the original writable
    // description, not only by a readonly reader access mode.
    assert!(source.write_at(&[0xff], 0).is_err());
    assert!(source.set_len(9).is_err());
    assert!(source.set_len(7).is_err());
    assert!(fcntl_add_seals(&source, SealFlags::empty()).is_err());
    drop(source);
    reader.rewind().unwrap();
    reader.read_exact(&mut bytes).unwrap();
    assert_eq!(bytes, PAYLOAD); // Parent/original closure cannot invalidate owner.
    assert_eq!(reader.metadata().unwrap().nlink(), 0);
    reader
}

/// A memfd without every seal, or of the wrong size, is refused.
fn seal_and_size_refusals() {
    let unsealed = memfd(&PAYLOAD, SealFlags::empty());
    assert_eq!(open_sealed_archive_fd(descriptor(&unsealed), 8).err(), Some(InputBindingError::Metadata));
    drop(unsealed);
    for omitted in [SealFlags::WRITE, SealFlags::GROW, SealFlags::SHRINK, SealFlags::SEAL] {
        let partial = memfd(&PAYLOAD, required() & !omitted);
        assert_eq!(open_sealed_archive_fd(descriptor(&partial), 8).err(), Some(InputBindingError::Metadata));
        drop(partial);
    }
    for bytes in [&PAYLOAD[..7], &[0u8; 9][..]] {
        let wrong = memfd(bytes, required());
        assert_eq!(open_sealed_archive_fd(descriptor(&wrong), 8).err(), Some(InputBindingError::Range));
        drop(wrong);
    }
}

/// Regular files, directories, closed and out-of-range descriptors are refused; returns the opened regular file.
fn descriptor_refusals(fixture: &OwnFixture) -> File {
    let regular = File::open(&fixture.path).unwrap();
    assert_eq!(regular.metadata().unwrap().nlink(), 1);
    assert_eq!(open_sealed_archive_fd(descriptor(&regular), 8).err(), Some(InputBindingError::Range));
    let directory = File::open(&fixture.directory).unwrap();
    assert_eq!(open_sealed_archive_fd(descriptor(&directory), 8).err(), Some(InputBindingError::Range));
    drop(directory);
    let closed = memfd(&PAYLOAD, required());
    let closed_fd = descriptor(&closed);
    drop(closed);
    assert_eq!(open_sealed_archive_fd(closed_fd, 8).err(), Some(InputBindingError::Read));
    for fd in [0, u32::MAX] {
        assert_eq!(open_sealed_archive_fd(fd, 8).err(), Some(InputBindingError::Range));
    }
    regular
}

/// Exercise the actual bounded pread SHA verifier; independent literal digest
/// acceptance is metadata-only, never substituted for production pins.
fn provenance_checks(mut regular: File) {
    regular.seek(SeekFrom::Start(3)).unwrap();
    assert_eq!(verify_open_provenance(&regular, PAYLOAD_SHA), Ok(()));
    assert_eq!(regular.stream_position().unwrap(), 3);
    let mut corrupt = PAYLOAD_SHA;
    corrupt[31] ^= 1;
    assert_eq!(verify_open_provenance(&regular, corrupt), Err(InputBindingError::Metadata));
    assert_eq!(verify_open_provenance(&regular, PROVENANCE_DIGEST), Err(InputBindingError::Metadata));
    assert_eq!(regular.stream_position().unwrap(), 3);
}

#[test]
fn inherited_real_memfd_requires_irreversible_seals_and_independent_owned_handle() {
    let fixture = OwnFixture::new();
    let reader = sealed_reader_survives_source();
    seal_and_size_refusals();
    let regular = descriptor_refusals(&fixture);

    // Public admission never uses the tiny override. It cannot return a loader
    // capability for this legitimate sealed8B inode, even with a real provenance.
    assert_eq!(PINNED_ARCHIVE_BYTES, 55_295_529_472);
    assert_eq!(
        InheritedKarArchive::open(descriptor(&reader), fixture.path.clone()).err(),
        Some("inherited KAR descriptor is not a pinned sealed archive")
    );
    provenance_checks(regular);
    drop(reader);
    let directory = fixture.directory.clone();
    drop(fixture);
    assert!(!directory.exists());
    println!(
        "INHERITED_KAR_SEALS COMPLETE bytes=8 fd_refusals=13 provenance_refusals=2 kernel_irreversible=4 \
         cleanup=complete"
    );
}
