//! Core types of the Qwen FFI layer: model dimensions N, HC and H, the Operation enum with its lists,
//! the launch Layout, the producer Receipt, the PTX Asset and PTX proof memo, and the router receipt and asset.

use super::OnceLock;

pub(in super::super) const N: usize = 2560;
pub(in super::super) const HC: usize = 4;
pub(in super::super) const H: usize = 320;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(in super::super) enum Operation {
    Down,
    Up,
    InjectProjection,
    Norm,
    DownSilu,
    LayerGate,
    FinalGate,
    InjectResidual,
    Bf16,
    RouteTop10,
    GdnConv,
    GdnQk,
    GdnBeta,
    GdnGate,
    GdnStep,
    GdnOutNorm,
    PleValue,
    PleNorm,
    PleGate,
    PleBroadcast,
    PleConv,
    PleResidual,
    MoeSwiglu,
    MoeSharedScalar,
    MoeSharedScale,
    MoeCombine,
    QsaSplit,
    QsaNormQ,
    QsaNormK,
    QsaNormIndexQ,
    QsaRopeQ,
    QsaRopeK,
    QsaRopeIndexQ,
    QsaIndexAppend,
    QsaPackKv,
    QsaBlockScores,
    QsaBlockTopk,
    QsaAttend,
    QsaGate,
    KarPleScatter,
    KarPleDecode,
    MtpEmbeddingNorm,
    MtpHiddenNorm,
    MtpBroadcast,
    MtpDenseChunk,
    MtpDenseMerge,
    MtpGrAttentionDown,
    MtpGrAttentionUp,
    MtpGrMlpDown,
    MtpGrMlpUp,
    MtpQuant2560,
    MtpQuant640,
    MtpS2GateUp,
    MtpS2Down,
    MtpS2Swiglu,
    MtpS2GateUpFull,
    MtpS2DownFull,
    PleValueFull,
}
pub(in super::super) const OPERATIONS: [Operation; 58] = [
    Operation::Down,
    Operation::Up,
    Operation::InjectProjection,
    Operation::Norm,
    Operation::DownSilu,
    Operation::LayerGate,
    Operation::FinalGate,
    Operation::InjectResidual,
    Operation::Bf16,
    Operation::RouteTop10,
    Operation::GdnConv,
    Operation::GdnQk,
    Operation::GdnBeta,
    Operation::GdnGate,
    Operation::GdnStep,
    Operation::GdnOutNorm,
    Operation::PleValue,
    Operation::PleNorm,
    Operation::PleGate,
    Operation::PleBroadcast,
    Operation::PleConv,
    Operation::PleResidual,
    Operation::MoeSwiglu,
    Operation::MoeSharedScalar,
    Operation::MoeSharedScale,
    Operation::MoeCombine,
    Operation::QsaSplit,
    Operation::QsaNormQ,
    Operation::QsaNormK,
    Operation::QsaNormIndexQ,
    Operation::QsaRopeQ,
    Operation::QsaRopeK,
    Operation::QsaRopeIndexQ,
    Operation::QsaIndexAppend,
    Operation::QsaPackKv,
    Operation::QsaBlockScores,
    Operation::QsaBlockTopk,
    Operation::QsaAttend,
    Operation::QsaGate,
    Operation::KarPleScatter,
    Operation::KarPleDecode,
    Operation::MtpEmbeddingNorm,
    Operation::MtpHiddenNorm,
    Operation::MtpBroadcast,
    Operation::MtpDenseChunk,
    Operation::MtpDenseMerge,
    Operation::MtpGrAttentionDown,
    Operation::MtpGrAttentionUp,
    Operation::MtpGrMlpDown,
    Operation::MtpGrMlpUp,
    Operation::MtpQuant2560,
    Operation::MtpQuant640,
    Operation::MtpS2GateUp,
    Operation::MtpS2Down,
    Operation::MtpS2Swiglu,
    Operation::MtpS2GateUpFull,
    Operation::MtpS2DownFull,
    Operation::PleValueFull,
];
pub(in super::super) const QSA_OPERATIONS: [Operation; 13] = [
    Operation::QsaSplit,
    Operation::QsaNormQ,
    Operation::QsaNormK,
    Operation::QsaNormIndexQ,
    Operation::QsaRopeQ,
    Operation::QsaRopeK,
    Operation::QsaRopeIndexQ,
    Operation::QsaIndexAppend,
    Operation::QsaPackKv,
    Operation::QsaBlockScores,
    Operation::QsaBlockTopk,
    Operation::QsaAttend,
    Operation::QsaGate,
];

#[derive(Clone, Copy)]
pub(in super::super) struct Layout {
    pub bytes: [usize; 9],
    pub align: [u64; 9],
    pub count: usize,
    pub outputs: u16,
    pub rows: u32,
    pub columns: u32,
    pub grid: u32,
    pub grid_z: u32,
    pub grid_y: u32,
    pub shared_bytes: u32,
    // Fixed ABI scalar (value, parameter index); never caller-controlled geometry.
    pub integer: Option<(u32, usize)>,
    pub block: u32,
    pub block_y: u32,
    pub projection: bool,
}

/// Immutable producer receipt. Only the closed map below can admit production
/// bytes. Its pin is separately frozen; computing a hash is not qualification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Receipt {
    pub version: u32,
    pub source_sha256: [u8; 32],
    // Frozen file bytes excluding the single ABI-only terminating NUL.
    pub ptx_sha256: [u8; 32],
    pub oracle_sha256: [u8; 32],
    pub compiler: &'static str,
    pub compiler_flags: &'static str,
    pub qualification_receipt: &'static str,
    pub comparison: &'static str,
    pub abi_version: u32,
    pub topology: [u32; 3],
}
pub(in super::super) struct Asset {
    pub operation: Operation,
    pub ptx: &'static [u8],
    pub receipt: Receipt,
    pub pin: Receipt,
}
// Only immutable code bytes are memoized. GPU handles, context ownership and
// all operation/receipt checks remain outside this process-local content proof.
pub(super) struct PtxProof {
    pub(super) ptx: &'static [u8],
    pub(super) digest: [u8; 32],
}
pub(super) static PTX_PROOFS: [OnceLock<PtxProof>; OPERATIONS.len()] = [const { OnceLock::new() }; OPERATIONS.len()];
// Finite router component admission. This is not a full-model capability.
pub(super) const ROUTE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x4b, 0xd2, 0xc9, 0xc4, 0xe1, 0x0b, 0x9a, 0xa0, 0xbc, 0xc2, 0xb1, 0xa8, 0x60, 0xf6, 0x7d, 0xb0, 0x4f, 0x01,
        0xd1, 0x7f, 0x59, 0xc9, 0x3b, 0xde, 0xa0, 0xae, 0x42, 0x67, 0x90, 0xd6, 0x73, 0x73,
    ],
    ptx_sha256: [
        0x48, 0x04, 0xcc, 0xad, 0xee, 0x77, 0xaa, 0xbd, 0xa8, 0x80, 0xfb, 0xc0, 0xa5, 0xb3, 0x4f, 0x10, 0xe8, 0x58,
        0x51, 0xc1, 0x69, 0xea, 0xa8, 0x96, 0xf3, 0x31, 0x4b, 0xed, 0x64, 0x78, 0xe2, 0x25,
    ],
    oracle_sha256: [
        0x00, 0x6c, 0xde, 0x3f, 0xa5, 0xbc, 0xdb, 0x72, 0x1c, 0x8e, 0x8d, 0x8a, 0x7b, 0xdc, 0x10, 0x94, 0xb1, 0xd2,
        0xff, 0x09, 0xec, 0x7b, 0xdc, 0x9b, 0x3a, 0x18, 0x55, 0xe4, 0x94, 0xd8, 0xd3, 0x9e,
    ],
    compiler: "NVCC 12.8.93; CUDA 12.8.1; GCC 13.3",
    compiler_flags: "-ptx -O3 -std=c++17 -arch=compute_120; no --use_fast_math",
    qualification_receipt: "STRA-166 b31a40ef-50b1-4ece-8d9d-1467c1feb388",
    comparison: "RTX5090 driver595.91.07: five synthetic cases, 50 IDs and 50 F32 weight bits exact against unchanged \
        native oracle; model quality unqualified",
    abi_version: 1,
    topology: [512, 10, 1],
};
pub(super) const ROUTE_ASSET: Asset = Asset {
    operation: Operation::RouteTop10,
    ptx: concat!(include_str!("../moe_route_top10.ptx"), "\0").as_bytes(),
    receipt: ROUTE_RECEIPT,
    pin: ROUTE_RECEIPT,
};
