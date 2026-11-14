//! The pinned MTP pack: byte sizes, read limits and file digests of `dense.txt`, `dense.bin` and `experts.bin`, and
//! the `MtpWeights`, `MtpRows` and `MtpIndex` owners that hold its files and rows.

use super::{BindingIdentity, File, MtpKind};

pub(super) const DENSE_BYTES: u64 = 116_099_072;
pub(super) const EXPERT_BYTES: u64 = 707_788_800;
pub(super) const EXPERT_BLOB: u64 = 1_382_400;
pub(super) const INDEX_BYTES: u64 = 1851;
pub(super) const MAX_ROWS: usize = 64;
pub(super) const MAX_READ: usize = 1_310_720;
pub(super) const INDEX_LIMIT: usize = 65_536;
pub(super) const FILE_PINS: [(&str, u64, &str); 3] = [
    ("dense.txt", INDEX_BYTES, "991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd"),
    ("dense.bin", DENSE_BYTES, "c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a"),
    ("experts.bin", EXPERT_BYTES, "09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f"),
];

/// Validation-only receipt. This cannot construct a verified weights owner.
pub(super) struct MtpIndex;

/// Bytes remain local to the runtime; no device/raw file owner escapes.
pub(crate) struct MtpRows {
    pub(super) kind: MtpKind,
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) bytes: Vec<u8>,
}

pub(crate) struct MtpWeights {
    pub(super) identity: BindingIdentity,
    pub(super) _index: File,
    pub(super) dense: File,
    pub(super) experts: File,
}
