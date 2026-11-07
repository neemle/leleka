//! The GGML type table of `Kind`: Original type id and `(elements, bytes)` per block, one row per variant.
use super::Kind;

/// One row per `Kind` variant, in declaration order.
pub(super) struct KindInfo {
    pub(super) kind: Kind,
    /// The Original (ggml) type id.
    pub(super) id: i32,
    /// Elements per block.
    pub(super) block_elems: usize,
    /// Bytes per block.
    pub(super) block_bytes: usize,
}

const fn row(kind: Kind, id: i32, block_elems: usize, block_bytes: usize) -> KindInfo {
    KindInfo { kind, id, block_elems, block_bytes }
}

pub(super) const KIND_COUNT: usize = 28;

pub(super) static KIND_TABLE: [KindInfo; KIND_COUNT] = [
    row(Kind::F32, 0, 1, 4),
    row(Kind::F16, 1, 1, 2),
    row(Kind::Q4Zero, 2, 32, 18),
    row(Kind::Q4One, 3, 32, 20),
    row(Kind::Q5Zero, 6, 32, 22),
    row(Kind::Q5One, 7, 32, 24),
    row(Kind::Q8Zero, 8, 32, 34),
    row(Kind::Q2K, 10, 256, 84),
    row(Kind::Q3K, 11, 256, 110),
    row(Kind::Q4K, 12, 256, 144),
    row(Kind::Q5K, 13, 256, 176),
    row(Kind::Q6K, 14, 256, 210),
    row(Kind::Iq2Xxs, 16, 256, 66),
    row(Kind::Iq2Xs, 17, 256, 74),
    row(Kind::Iq3Xxs, 18, 256, 98),
    row(Kind::Iq1S, 19, 256, 50),
    row(Kind::Iq4Nl, 20, 32, 18),
    row(Kind::Iq3S, 21, 256, 110),
    row(Kind::Iq2S, 22, 256, 82),
    row(Kind::Iq4Xs, 23, 256, 136),
    row(Kind::Iq1M, 29, 256, 56),
    row(Kind::Bf16, 30, 1, 2),
    row(Kind::Tq1, 34, 256, 54),
    row(Kind::Tq2, 35, 256, 66),
    row(Kind::MxFp4, 39, 32, 17),
    row(Kind::NvFp4, 40, 64, 36),
    row(Kind::Q1Zero, 41, 128, 18),
    row(Kind::Q2Zero, 42, 64, 18),
];

// `Kind::info` indexes the table by discriminant: every row must sit at its variant's discriminant.
const _: () = {
    let mut i = 0;
    while i < KIND_COUNT {
        assert!(KIND_TABLE[i].kind as usize == i);
        i += 1;
    }
};

impl Kind {
    /// The table row of this variant.
    pub(super) fn info(self) -> &'static KindInfo {
        &KIND_TABLE[self as usize]
    }
}
