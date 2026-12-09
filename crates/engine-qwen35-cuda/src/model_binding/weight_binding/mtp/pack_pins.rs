//! The pinned MTP packs: per served model the draft shape and the sizes and digests of `dense.txt`, `dense.bin` and
//! `experts.bin`, the read limits, and the `MtpWeights`, `MtpRows` and `MtpIndex` owners that hold its files and rows.

use super::{BindingIdentity, File, InputBindingError, InputResult, MtpKind};
use leleka_cuda_driver::DraftShape;

pub(super) const MAX_ROWS: usize = 64;
pub(super) const MAX_READ: usize = 1_310_720;
pub(super) const INDEX_LIMIT: usize = 65_536;

/// The three files of one pack: name, bytes and SHA-256.
pub(super) type FilePins = [(&'static str, u64, &'static str); 3];

/// One pinned pack.
pub(super) struct MtpPack {
    pub(super) shape: DraftShape,
    /// Whether `dense.bin` also stores the three indexer tensors, which the draft never reads.
    pub(super) indexer: bool,
    pub(super) files: FilePins,
}

impl MtpPack {
    pub(super) fn index_bytes(&self) -> u64 {
        self.files[0].1
    }
    pub(super) fn dense_bytes(&self) -> u64 {
        self.files[1].1
    }
    pub(super) fn expert_bytes(&self) -> u64 {
        self.files[2].1
    }
}

/// Flash-Next: the converted MTP checkpoint (`tools/mtp_rt.py`).
pub(super) static FLASH_NEXT_PACK: MtpPack = MtpPack {
    shape: DraftShape::FLASH_NEXT,
    indexer: true,
    files: [
        ("dense.txt", 1851, "991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd"),
        ("dense.bin", 116_099_072, "c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a"),
        ("experts.bin", 707_788_800, "09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f"),
    ],
};

/// Qwen4-35B-A3B: `tools mtp-rt-from-model` over blk.40 of `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`.
pub(super) static QWEN4_35B_PACK: MtpPack = MtpPack {
    shape: DraftShape::QWEN4_35B,
    indexer: false,
    files: [
        ("dense.txt", 1641, "4e30e59ce231730fadb099af8fd33edbe3651f65bf8ff2d10eb44e26e5a2ee2d"),
        ("dense.bin", 67_713_024, "14327c1db9ba6286a08c641a162338363a85de3b2e8deed62b057513be8ff516"),
        ("experts.bin", 226_492_416, "984f4e3f16efdfef153690e902266cdd31689bfc06a1f38412cc85d051e39cd7"),
    ],
};

/// The pack of the model whose kernels the serving context runs.
pub(super) fn pack_of(shape: DraftShape) -> InputResult<&'static MtpPack> {
    [&FLASH_NEXT_PACK, &QWEN4_35B_PACK]
        .into_iter()
        .find(|pack| pack.shape == shape)
        .ok_or(InputBindingError::UnsupportedKind)
}

/// The 32 digest bytes of a 64-character hex pin.
pub(super) fn decode_pin(pin: &str) -> InputResult<[u8; 32]> {
    let mut expected = [0u8; 32];
    if pin.len() != 64 {
        return Err(InputBindingError::Metadata);
    }
    for (i, byte) in expected.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&pin[i * 2..i * 2 + 2], 16).map_err(|_| InputBindingError::Metadata)?;
    }
    Ok(expected)
}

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
    pub(super) pack: &'static MtpPack,
    pub(super) _index: File,
    pub(super) dense: File,
    pub(super) experts: File,
}
