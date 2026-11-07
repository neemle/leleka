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

/// A sealed memfd that holds only the byte ranges the serve path reads (`leleka_model_format::kar::Extent`); the rest
/// is a hole.
struct SparseArchive {
    /// Pinned SHA-256 of the extents (`digest_extents_with`): what the verifier checks instead of the archive's
    /// SHA-256.
    extents_sha256: [u8; 32],
    /// The page-aligned extents, derived from the header and directory of the memfd (metadata reads only).
    extents: Vec<leleka_model_format::kar::Extent>,
}

/// The Windows counterpart of the Linux file checks. No sealing and no mode bits exist here, so the form is the
/// same weaker one as Linux's `open_read_only_file`: the pinned length, one regular file, a share mode that keeps
/// every writer out while the process holds the file, and the full SHA-256 plus every payload CRC at load.
#[cfg(target_os = "windows")]
mod win_archive;

#[cfg(all(test, target_os = "linux"))]
#[path = "qwen4exp_inherited_kar_gpu.rs"]
mod inherited_kar_tests;

#[derive(Clone, Copy)]
pub(crate) struct KarRowPacket {
    payload: [u8; 50],
    partition: u16,
}
/// `KarPleBinding::row_reader`: the PLE rows read from a thread of its own (a duplicate of the archive handle).
pub(crate) struct KarRowReader {
    reader: leleka_model_format::kar::KarPleRowReader,
}
pub(crate) struct KarPleBinding {
    identity: BindingIdentity,
    archive: RefCell<VerifiedKarPleArtifact>,
    archive_digest: [u8; 32],
    profile_digest: [u8; 32],
    books: Box<[[u16; 4]]>,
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

const NATIVE_DIGESTS: [[u8; 32]; 2] = [
    [
        76, 30, 178, 206, 180, 145, 94, 17, 146, 244, 243, 134, 2, 24, 151, 189, 229, 106, 151, 244, 10, 11, 183, 139,
        184, 100, 101, 224, 247, 210, 172, 163,
    ],
    [
        49, 107, 70, 243, 162, 219, 214, 140, 144, 15, 67, 19, 106, 185, 68, 159, 157, 204, 55, 37, 223, 216, 199, 148,
        132, 124, 32, 75, 193, 97, 225, 19,
    ],
];

const ARCHIVE_DIGEST: [u8; 32] = [
    0x53, 0x6d, 0x61, 0x2c, 0xa6, 0x0e, 0xab, 0x46, 0x0c, 0xb9, 0x78, 0xf5, 0x17, 0x48, 0xfc, 0x6f, 0xa4, 0xe9, 0xd6,
    0x11, 0xd4, 0x60, 0x1e, 0x77, 0x78, 0x84, 0xe8, 0xb5, 0x13, 0x85, 0xaf, 0xa5,
];

const PROVENANCE_DIGEST: [u8; 32] = [
    0x3e, 0xdc, 0xeb, 0x51, 0x2c, 0x38, 0x6e, 0xa4, 0x55, 0x2a, 0x3e, 0x5d, 0x3d, 0x49, 0xfb, 0xd8, 0x41, 0xf7, 0xbd,
    0x1b, 0x31, 0x4a, 0xeb, 0xa8, 0xb2, 0xa8, 0x7a, 0xc8, 0x11, 0xa8, 0xa6, 0xb5,
];

const VIRTUAL_F32_DIGEST: [u8; 32] = [
    0xc8, 0x9b, 0xfc, 0xea, 0x7b, 0x1c, 0x97, 0x9a, 0xd2, 0xe9, 0xe6, 0x4c, 0x59, 0xfc, 0xc3, 0xc0, 0x3f, 0xc4, 0x14,
    0xb3, 0x45, 0xc5, 0xf4, 0x7f, 0x02, 0x7c, 0xe0, 0xba, 0x99, 0x01, 0x54, 0x79,
];

const PART0_F32_DIGEST: [u8; 32] = [
    0x94, 0xf8, 0x3e, 0x0c, 0x08, 0x1f, 0xd9, 0x2a, 0x82, 0x4c, 0xb7, 0x4a, 0x0d, 0x67, 0xc6, 0xfc, 0x22, 0x61, 0xaf,
    0x10, 0x1d, 0xee, 0x25, 0x1a, 0x41, 0x1a, 0x6b, 0xb5, 0xf0, 0x66, 0x46, 0x81,
];

const PART1_F32_DIGEST: [u8; 32] = [
    0x06, 0x62, 0x37, 0x54, 0xd1, 0x37, 0x3d, 0xd5, 0x0f, 0x21, 0xec, 0x99, 0x38, 0x0f, 0xb3, 0xe7, 0x82, 0x3e, 0xb3,
    0xc9, 0x99, 0x37, 0x00, 0xee, 0x07, 0x19, 0x65, 0x24, 0x2d, 0xc7, 0xeb, 0x15,
];

#[cfg(test)]
mod pinned_profile_tests;

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
mod private_copy;

mod impl_inheritedkararchive;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use impl_inheritedkararchive::check_read_only_archive;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use impl_inheritedkararchive::open_read_only_archive;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use impl_inheritedkararchive::open_sealed_archive_fd;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use impl_inheritedkararchive::reopen_read_only_archive;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use impl_inheritedkararchive::verify_open_provenance;
mod load_pinned_inherited_archive_fn;
#[allow(unused_imports)]
use load_pinned_inherited_archive_fn::error;
#[allow(unused_imports)]
use load_pinned_inherited_archive_fn::input_diagnostic;
#[allow(unused_imports)]
use load_pinned_inherited_archive_fn::input_failure;
#[allow(unused_imports)]
use load_pinned_inherited_archive_fn::kar_diagnostic;
#[allow(unused_imports)]
use load_pinned_inherited_archive_fn::kar_failure;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
pub(crate) use load_pinned_inherited_archive_fn::load_pinned_inherited_archive;
#[cfg(target_os = "windows")]
#[allow(unused_imports)]
pub(crate) use load_pinned_inherited_archive_fn::load_pinned_inherited_archive;
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
#[allow(unused_imports)]
pub(crate) use load_pinned_inherited_archive_fn::load_pinned_inherited_archive;
#[allow(unused_imports)]
use load_pinned_inherited_archive_fn::log_startup_read;
mod pinned_profile_fn;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
pub(crate) use pinned_profile_fn::load_pinned_archive;
#[cfg(not(target_os = "linux"))]
#[allow(unused_imports)]
pub(crate) use pinned_profile_fn::load_pinned_archive;
#[allow(unused_imports)]
use pinned_profile_fn::pinned_parts;
#[allow(unused_imports)]
pub(crate) use pinned_profile_fn::pinned_profile;
#[allow(unused_imports)]
use pinned_profile_fn::pinned_profile_spec;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use pinned_profile_fn::verify_pinned_provenance;
