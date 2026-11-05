//! Private fixed GR ABI. No executable or entry name comes from a caller.
use crate::{Error, Result, ffi};
use std::{
    ffi::{CStr, c_void},
    ptr::NonNull,
    sync::OnceLock,
};

pub(super) const N: usize = 2560;
pub(super) const HC: usize = 4;
pub(super) const H: usize = 320;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Operation {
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
pub(super) const OPERATIONS: [Operation; 58] = [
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
pub(super) const QSA_OPERATIONS: [Operation; 13] = [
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
pub(super) struct Layout {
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
pub(super) struct Receipt {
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
pub(super) struct Asset {
    pub operation: Operation,
    pub ptx: &'static [u8],
    pub receipt: Receipt,
    pub pin: Receipt,
}
// Only immutable code bytes are memoized. GPU handles, context ownership and
// all operation/receipt checks remain outside this process-local content proof.
struct PtxProof {
    ptx: &'static [u8],
    digest: [u8; 32],
}
static PTX_PROOFS: [OnceLock<PtxProof>; OPERATIONS.len()] =
    [const { OnceLock::new() }; OPERATIONS.len()];

#[cfg(test)]
#[path = "asset_validation_cache_tests.rs"]
mod asset_validation_cache_tests;
// Finite router component admission. This is not a full-model capability.
const ROUTE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x4b, 0xd2, 0xc9, 0xc4, 0xe1, 0x0b, 0x9a, 0xa0, 0xbc, 0xc2, 0xb1, 0xa8, 0x60, 0xf6, 0x7d,
        0xb0, 0x4f, 0x01, 0xd1, 0x7f, 0x59, 0xc9, 0x3b, 0xde, 0xa0, 0xae, 0x42, 0x67, 0x90, 0xd6,
        0x73, 0x73,
    ],
    ptx_sha256: [
        0x48, 0x04, 0xcc, 0xad, 0xee, 0x77, 0xaa, 0xbd, 0xa8, 0x80, 0xfb, 0xc0, 0xa5, 0xb3, 0x4f,
        0x10, 0xe8, 0x58, 0x51, 0xc1, 0x69, 0xea, 0xa8, 0x96, 0xf3, 0x31, 0x4b, 0xed, 0x64, 0x78,
        0xe2, 0x25,
    ],
    oracle_sha256: [
        0x00, 0x6c, 0xde, 0x3f, 0xa5, 0xbc, 0xdb, 0x72, 0x1c, 0x8e, 0x8d, 0x8a, 0x7b, 0xdc, 0x10,
        0x94, 0xb1, 0xd2, 0xff, 0x09, 0xec, 0x7b, 0xdc, 0x9b, 0x3a, 0x18, 0x55, 0xe4, 0x94, 0xd8,
        0xd3, 0x9e,
    ],
    compiler: "NVCC 12.8.93; CUDA 12.8.1; GCC 13.3",
    compiler_flags: "-ptx -O3 -std=c++17 -arch=compute_120; no --use_fast_math",
    qualification_receipt: "STRA-166 b31a40ef-50b1-4ece-8d9d-1467c1feb388",
    comparison: "RTX5090 driver595.91.07: five synthetic cases, 50 IDs and 50 F32 weight bits exact against unchanged native oracle; model quality unqualified",
    abi_version: 1,
    topology: [512, 10, 1],
};
const ROUTE_ASSET: Asset = Asset {
    operation: Operation::RouteTop10,
    ptx: concat!(include_str!("moe_route_top10.ptx"), "\0").as_bytes(),
    receipt: ROUTE_RECEIPT,
    pin: ROUTE_RECEIPT,
};
// Source-ordered BF16 component admission; model/actual-alpha gates remain separate.
const BF16_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0xd2, 0xab, 0x43, 0xbd, 0x68, 0x1d, 0x2e, 0x63, 0x41, 0x72, 0xd8, 0xcc, 0x9b, 0xff, 0x87,
        0xfb, 0x82, 0xe8, 0x06, 0x7c, 0x8e, 0x23, 0x2f, 0xf7, 0x8b, 0xf9, 0x61, 0xb0, 0x0d, 0x6d,
        0x84, 0x53,
    ],
    ptx_sha256: [
        0x04, 0x45, 0x43, 0xf6, 0x81, 0xbb, 0x23, 0xeb, 0x9c, 0xae, 0x60, 0x2b, 0x1a, 0x16, 0xaa,
        0x7b, 0x23, 0x86, 0xd6, 0xd5, 0xc3, 0xb1, 0x5c, 0xc4, 0x19, 0x87, 0x33, 0x8b, 0xd6, 0x13,
        0xb1, 0xc3,
    ],
    oracle_sha256: [
        0x70, 0xb4, 0x47, 0x95, 0x52, 0x8f, 0xb7, 0x3d, 0x63, 0x6b, 0xe5, 0x91, 0x4d, 0x60, 0xf0,
        0xad, 0xaa, 0x84, 0x9a, 0x48, 0xcc, 0x38, 0xf3, 0x09, 0xd3, 0x27, 0xa2, 0x97, 0x6c, 0x3e,
        0xd3, 0xda,
    ],
    compiler: "candidate manual PTX9.0, installed Driver595.91.07 JIT; unchanged original NVCC12.8.93/GCC13.3",
    compiler_flags: "candidate two ordered fma.rn.ftz, native adaptive/XOR order; original -O3 -arch=sm_120 --use_fast_math --ftz=true --fmad=true",
    qualification_receipt: "STRA-145 ba39263f-610a-41b2-895a-3f8fb2d404cf",
    comparison: "independent123-case frozen corpus30313768,246pairs174024words: exact nonNaN bits/signzero/Inf, equalNaNclass and canaries; CUDA13offlineassembly/actualalpha/fullmodel open",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const BF16_ASSETS: [Asset; 4] = [
    Asset {
        operation: Operation::Down,
        ptx: concat!(include_str!("bf16_f32_mmvf.ptx"), "\0").as_bytes(),
        receipt: BF16_RECEIPT,
        pin: BF16_RECEIPT,
    },
    Asset {
        operation: Operation::Up,
        ptx: concat!(include_str!("bf16_f32_mmvf.ptx"), "\0").as_bytes(),
        receipt: BF16_RECEIPT,
        pin: BF16_RECEIPT,
    },
    Asset {
        operation: Operation::InjectProjection,
        ptx: concat!(include_str!("bf16_f32_mmvf.ptx"), "\0").as_bytes(),
        receipt: BF16_RECEIPT,
        pin: BF16_RECEIPT,
    },
    Asset {
        operation: Operation::Bf16,
        ptx: concat!(include_str!("bf16_f32_mmvf.ptx"), "\0").as_bytes(),
        receipt: BF16_RECEIPT,
        pin: BF16_RECEIPT,
    },
];
// Default PLE component admission on its declared finite-intermediate domain.
const PLE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x91, 0x0a, 0xb4, 0x2d, 0x01, 0x70, 0xeb, 0xdd, 0xc9, 0xa5, 0xf2, 0xfb, 0xb3, 0x14, 0x66,
        0xf3, 0xd2, 0xcf, 0x0d, 0x5a, 0x25, 0x41, 0x03, 0xc1, 0xdb, 0xc6, 0x8e, 0xd0, 0xb4, 0x09,
        0x4e, 0x6d,
    ],
    ptx_sha256: [
        0xb1, 0x4c, 0x64, 0x24, 0xb3, 0x4a, 0x4f, 0xba, 0xc6, 0x8a, 0xe3, 0x33, 0xad, 0xf9, 0x77,
        0xe1, 0xa3, 0xff, 0x93, 0xe5, 0x0a, 0xe9, 0x97, 0x52, 0x8b, 0xb9, 0xa2, 0x33, 0xdf, 0xe7,
        0x04, 0x86,
    ],
    oracle_sha256: [
        0xaf, 0xcd, 0x6e, 0xfa, 0xc5, 0x91, 0xac, 0xf6, 0xc7, 0xff, 0x95, 0xd8, 0xc7, 0x56, 0xa7,
        0x82, 0xcf, 0xa6, 0xdb, 0xb4, 0x49, 0x01, 0x46, 0xf9, 0x24, 0xcb, 0x32, 0xa5, 0x5d, 0x9d,
        0x62, 0x62,
    ],
    compiler: "NVCC 12.8.93; CUDA 12.8.1; installed Driver595.91.07; SM120",
    compiler_flags: "-ptx -O3 -std=c++17 -arch=sm_120 --ftz=false --prec-div=true --prec-sqrt=true --fmad=true",
    qualification_receipt: "STRA-161 ada1a470-76ad-47af-a326-e388ae592d51",
    comparison: "Frozen default-PLE corpus:26 exact-bit comparisons709196 values;5 failure-only intermediate refusals; narrowed finite-intermediate domain; fullmodel and actual weight-payload quality open",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const PLE_ASSETS: [Asset; 6] = [
    ple_asset(Operation::PleValue),
    ple_asset(Operation::PleNorm),
    ple_asset(Operation::PleGate),
    ple_asset(Operation::PleBroadcast),
    ple_asset(Operation::PleConv),
    ple_asset(Operation::PleResidual),
];
// Fixed whole Value component admitted after independent original40-tile GPU comparison.
const PLE_VALUE_FULL_RECEIPT: Receipt = Receipt {
    source_sha256: [
        0x07, 0x11, 0x54, 0x62, 0x3f, 0xad, 0x20, 0x57, 0x19, 0x03, 0x3f, 0x77, 0xe2, 0xab, 0x70,
        0xf8, 0xbf, 0x24, 0xe7, 0x43, 0xf7, 0x9c, 0x7c, 0x23, 0x18, 0x7b, 0x10, 0xfb, 0x87, 0xa6,
        0x3c, 0xa1,
    ],
    ptx_sha256: [
        0x61, 0x80, 0xf3, 0xde, 0xbc, 0x74, 0x34, 0x9d, 0x62, 0xe2, 0x9c, 0x17, 0xe0, 0x75, 0x17,
        0xac, 0x6c, 0x15, 0x1e, 0x71, 0xea, 0xe6, 0x72, 0x97, 0x85, 0x66, 0x49, 0x58, 0x84, 0x23,
        0x25, 0xd0,
    ],
    compiler: "NVCC 12.8.93; CUDA 12.8.1; GPU-hidden runc; pinned image520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66; SM120",
    compiler_flags: "-std=c++17 -O3 -ptx -arch=sm_120 --ftz=false --prec-div=true --prec-sqrt=true --fmad=true",
    qualification_receipt: "STRA-172 workResult7ae0dd7c-ab21-4bcc-ba13-9dd69837714a; RTX5090 installedDriver595.91.07; logSHA9a96689d44d7b228a9ebbda46cf96561ac92ee12d8adff75d25560dc9c9e491c",
    comparison: "Original40 admitted tile kernels FIRST versus whole2560 Value: 5120 finite exactF32bits ordinary/signedzero; last-row NaN with2559 unchanged prefix;6 guards; allocated0. Component only, no model/quality/performance/release claim",
    ..PLE_RECEIPT
};
const PLE_VALUE_FULL_ASSET: Asset = Asset {
    operation: Operation::PleValueFull,
    ptx: include_bytes!("ple_value_full_fixed.ptx"),
    receipt: PLE_VALUE_FULL_RECEIPT,
    pin: PLE_VALUE_FULL_RECEIPT,
};

// GR component admission: norm uses predeclared primitive intervals.
const GR_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0xba, 0x67, 0x57, 0xed, 0x53, 0x6b, 0xcd, 0x76, 0xca, 0xb5, 0xf7, 0x0d, 0xda, 0xed, 0x7e,
        0xe8, 0xd6, 0x8e, 0x2c, 0x81, 0xf7, 0xab, 0x21, 0x42, 0xc8, 0x2f, 0x08, 0x90, 0x2a, 0xa9,
        0xad, 0xdd,
    ],
    ptx_sha256: [
        0xde, 0xaa, 0x95, 0xe6, 0x1d, 0x25, 0xff, 0x87, 0xfd, 0x53, 0x1b, 0x62, 0xd5, 0xc2, 0x93,
        0x09, 0xb6, 0x9a, 0x37, 0x71, 0x18, 0x20, 0x4e, 0xef, 0xae, 0xe3, 0x10, 0xaf, 0x4e, 0xcf,
        0xfa, 0x8b,
    ],
    oracle_sha256: [
        0x8c, 0x10, 0x27, 0x4e, 0x86, 0x93, 0xbf, 0x8c, 0x3d, 0xdc, 0x85, 0x07, 0x37, 0x31, 0x84,
        0x1d, 0x62, 0xa8, 0x46, 0x73, 0x08, 0xf5, 0xa2, 0x9e, 0xd3, 0xb0, 0x7e, 0x44, 0x1f, 0x63,
        0xca, 0x28,
    ],
    compiler: "authored PTX9.0 norm RCP/FMA derivative; unchanged four NVCC12.8.93 postops",
    compiler_flags: "norm runtime cvt/rcp.approx.ftz/fma.rn.ftz matches actual d080 SASS DAG; postops byte unchanged",
    qualification_receipt: "STRA-169 actual GPU norm49d3b9ca-eed1-45b1-9845-d6fbf2199612; original10240 exact bits; batch4/16/64 scalar-first860160 exact bits; unchanged postops prior evidence",
    comparison: "Norm actual original10240 words zero differences and batch860160 words zero differences; allocated0; finite guards8; unchanged postops saturation23ae9aa8 prior; fullmodel quality/performance open",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const GR_ASSETS: [Asset; 5] = [
    gr_asset(Operation::Norm),
    gr_asset(Operation::DownSilu),
    gr_asset(Operation::LayerGate),
    gr_asset(Operation::FinalGate),
    gr_asset(Operation::InjectResidual),
];
// Native decomposed GDN: same-input, fixed-profile component admission only.
const GDN_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x59, 0xd3, 0xc2, 0x82, 0xed, 0xbf, 0x84, 0xfa, 0xe7, 0x9e, 0xfa, 0x7e, 0xaf, 0x0c, 0xca,
        0xce, 0xba, 0x92, 0xed, 0x74, 0x39, 0x8d, 0xc3, 0x88, 0x3b, 0xd4, 0xb0, 0xea, 0x1d, 0xe7,
        0xb4, 0x29,
    ],
    ptx_sha256: [
        0x7b, 0x2f, 0x20, 0x3c, 0xe1, 0xb1, 0xb4, 0xc7, 0xe6, 0x3b, 0xb5, 0x6a, 0x1f, 0x7c, 0x35,
        0x1a, 0x21, 0x3e, 0x1f, 0x5d, 0xf9, 0x71, 0x1a, 0xd2, 0xd8, 0xdb, 0x30, 0x47, 0xae, 0xad,
        0x9e, 0x25,
    ],
    oracle_sha256: [
        0xa9, 0x25, 0xa0, 0x93, 0x80, 0x6e, 0x2d, 0xca, 0xb1, 0xac, 0xf3, 0xe0, 0x64, 0xa7, 0x9a,
        0xdf, 0x78, 0xc4, 0xd1, 0x15, 0xc0, 0x6a, 0x86, 0xf9, 0xa6, 0xfd, 0x90, 0xf6, 0xd6, 0xda,
        0xee, 0x2c,
    ],
    compiler: "NVCC12.8.93 CUDA12.8.1; installed Driver595.91.07 JIT; SM120",
    compiler_flags: "-ptx -O3 -std=c++17 -arch=sm_120 --use_fast_math --fmad=true; nativeGDN=true fusedGDN=false",
    qualification_receipt: "STRA-163 92e3e33a-0803-4a5e-8ae0-edd4ae21949e + lowering8ceaf3e8 + pairedf71ac7b2; independent70d151b7",
    comparison: "63 same-input comparisons11808960 words exact; 14 paired primitive boundaries; identical33-op log DAG64964a52; finite-intermediate fixed-realization conditional component parity, not absolute-real/allfinite/unequal-upstream/fullmodel quality",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const GDN_ASSETS: [Asset; 6] = [
    gdn_asset(Operation::GdnConv),
    gdn_asset(Operation::GdnQk),
    gdn_asset(Operation::GdnBeta),
    gdn_asset(Operation::GdnGate),
    gdn_asset(Operation::GdnStep),
    gdn_asset(Operation::GdnOutNorm),
];
// Exact STRA-167 fixed-operator corpus admission; full-model quality remains open.
const MOE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0xbd, 0xd9, 0xd3, 0x2a, 0xf7, 0xcf, 0x5b, 0x11, 0x7f, 0xa9, 0xb1, 0xff, 0xae, 0x08, 0x83,
        0xbb, 0xc9, 0xc1, 0xbc, 0x33, 0x2d, 0x8e, 0xe8, 0x7c, 0x88, 0x72, 0x34, 0xa4, 0x00, 0x02,
        0x07, 0xee,
    ],
    ptx_sha256: [
        0xeb, 0x25, 0xf4, 0x5f, 0x2b, 0xf1, 0xcd, 0x3b, 0xe5, 0x7e, 0x0b, 0x5f, 0x32, 0x6a, 0x63,
        0xf6, 0x66, 0x05, 0x9a, 0x58, 0x70, 0x6d, 0x7a, 0x2b, 0xd4, 0x70, 0x52, 0x6c, 0x22, 0xc0,
        0xf6, 0x7a,
    ],
    oracle_sha256: [
        0xfb, 0x0a, 0xd5, 0x84, 0x81, 0xbc, 0xb8, 0x4b, 0x18, 0xa4, 0x37, 0xe6, 0x6b, 0x14, 0x56,
        0xd0, 0x26, 0x66, 0xf3, 0x97, 0x02, 0x17, 0xb1, 0x72, 0x9c, 0xa9, 0x7b, 0x2d, 0x84, 0xb2,
        0x99, 0x48,
    ],
    compiler: "NVCC12.8.93 CUDA12.8.1; installed Driver595.91.07; SM120",
    compiler_flags: "-ptx -O3 -std=c++17 -arch=sm_120 --fmad=true --ftz=false; explicit native SwiGLU intrinsics; legacy shared/combine ordinary flags",
    qualification_receipt: "STRA-167 1999cfbd-15c8-4edd-86fe-e51378eeb1ff; rawmanifest63742810",
    comparison: "Frozen10case corpus11524 F32words exact/signzero;3 malformed refusals; defined exponential saturation preserved; component profile only, no allfinite/fullmodel proof",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const MOE_ASSETS: [Asset; 4] = [
    moe_asset(Operation::MoeSwiglu),
    moe_asset(Operation::MoeSharedScalar),
    moe_asset(Operation::MoeSharedScale),
    moe_asset(Operation::MoeCombine),
];
// Fixed QSA component receipts; model quality and readiness remain separate.
const QSA_NATIVE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x35, 0xe3, 0x67, 0x29, 0x26, 0xfe, 0x27, 0xfe, 0xd1, 0x3f, 0x9e, 0x56, 0x01, 0x63, 0xd7,
        0xa4, 0xcf, 0x89, 0xe8, 0x27, 0xc6, 0x25, 0x6a, 0x3e, 0xde, 0x71, 0xf4, 0x87, 0xc7, 0xf8,
        0x5a, 0xb5,
    ],
    ptx_sha256: [
        0xd6, 0x04, 0x89, 0xfb, 0x70, 0xce, 0x43, 0x70, 0x04, 0x7b, 0xf5, 0x4f, 0xae, 0x8d, 0xd4,
        0x6d, 0xfb, 0x53, 0xbb, 0x73, 0xb1, 0x61, 0x8c, 0x58, 0x94, 0x29, 0x32, 0xa7, 0x89, 0xd0,
        0x64, 0xc5,
    ],
    oracle_sha256: [
        0x49, 0xde, 0xa1, 0xee, 0xc7, 0x2f, 0xd7, 0xb8, 0xe2, 0x97, 0x8a, 0x3a, 0xb1, 0xea, 0x03,
        0x96, 0x80, 0x6e, 0x02, 0x10, 0xf2, 0xa0, 0x22, 0x1a, 0xb4, 0x1e, 0x3e, 0x9b, 0x96, 0x0a,
        0xeb, 0x79,
    ],
    compiler: "NVCC12.8.93; SM120; installed Driver595.91.07/13020",
    compiler_flags: "-ptx -std=c++17 -O3 -arch=sm_120 --use_fast_math",
    qualification_receipt: "STRA16400fa6c92/00487c4a-67e2-41d2-9b92-a91c22d680e2; STRA165e8c27aa7",
    comparison: "59 original comparisons161245 exact words plus15 repair cases30336 exact words; attention DOUBLErelativeL1<=1e-5; fixed corpus/profile only, no fullmodel proof",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const QSA_SELECT_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x03, 0xdf, 0x9d, 0x4d, 0x42, 0xcf, 0x74, 0x2e, 0x4e, 0x06, 0x06, 0x8d, 0x30, 0xbf, 0xc3,
        0x0b, 0xf7, 0x30, 0x3f, 0xee, 0x18, 0x8f, 0xad, 0x45, 0x6b, 0x53, 0xa0, 0x78, 0x8c, 0x4f,
        0x1a, 0x7f,
    ],
    ptx_sha256: [
        0xe0, 0x94, 0xe1, 0x0f, 0x84, 0xcc, 0xa6, 0x12, 0xca, 0x28, 0x59, 0x6a, 0xa3, 0x94, 0xee,
        0x99, 0x9e, 0x33, 0xfe, 0x7b, 0xc8, 0x4b, 0x35, 0x9b, 0xfa, 0xb6, 0xda, 0x07, 0x30, 0xd4,
        0xa5, 0x19,
    ],
    oracle_sha256: [
        0x49, 0xde, 0xa1, 0xee, 0xc7, 0x2f, 0xd7, 0xb8, 0xe2, 0x97, 0x8a, 0x3a, 0xb1, 0xea, 0x03,
        0x96, 0x80, 0x6e, 0x02, 0x10, 0xf2, 0xa0, 0x22, 0x1a, 0xb4, 0x1e, 0x3e, 0x9b, 0x96, 0x0a,
        0xeb, 0x79,
    ],
    compiler: "NVCC12.8.93; SM120; installed Driver595.91.07/13020",
    compiler_flags: "-ptx -std=c++17 -O3 -arch=sm_120 --fmad=true --ftz=false",
    qualification_receipt: "STRA16400fa6c92/00487c4a-67e2-41d2-9b92-a91c22d680e2; STRA165e8c27aa7",
    comparison: "59 original comparisons161245 exact words plus15 repair cases30336 exact words; attention DOUBLErelativeL1<=1e-5; fixed corpus/profile only, no fullmodel proof",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const QSA_ATTENTION_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x78, 0xab, 0x8d, 0x92, 0x40, 0x96, 0x38, 0x76, 0xe2, 0xa1, 0x57, 0x8f, 0x84, 0x58, 0x94,
        0xcd, 0x38, 0xaf, 0x14, 0x8a, 0x37, 0x24, 0x2a, 0x2d, 0xfc, 0x9a, 0x86, 0x68, 0xaf, 0xeb,
        0x1b, 0xc6,
    ],
    ptx_sha256: [
        0x91, 0x21, 0x9c, 0xfb, 0xc1, 0xa7, 0x7c, 0x4b, 0xb6, 0x66, 0x61, 0x06, 0x0a, 0xc9, 0x39,
        0xa5, 0x0d, 0xc4, 0xc4, 0xd7, 0xd4, 0xdb, 0x8d, 0x50, 0xbc, 0x59, 0xfb, 0xcd, 0x16, 0x75,
        0x62, 0xb2,
    ],
    oracle_sha256: [
        0x49, 0xde, 0xa1, 0xee, 0xc7, 0x2f, 0xd7, 0xb8, 0xe2, 0x97, 0x8a, 0x3a, 0xb1, 0xea, 0x03,
        0x96, 0x80, 0x6e, 0x02, 0x10, 0xf2, 0xa0, 0x22, 0x1a, 0xb4, 0x1e, 0x3e, 0x9b, 0x96, 0x0a,
        0xeb, 0x79,
    ],
    compiler: "NVCC12.8.93; SM120; installed Driver595.91.07/13020",
    compiler_flags: "-ptx -std=c++17 -O3 -arch=sm_120 --fmad=true --ftz=false",
    qualification_receipt: "STRA16400fa6c92/00487c4a-67e2-41d2-9b92-a91c22d680e2; STRA165e8c27aa7",
    comparison: "59 original comparisons161245 exact words plus15 repair cases30336 exact words; attention DOUBLErelativeL1<=1e-5; fixed corpus/profile only, no fullmodel proof",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const QSA_GATE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x6b, 0x90, 0xb7, 0x48, 0xdf, 0x61, 0x0f, 0x26, 0xa4, 0x0b, 0x82, 0xeb, 0xba, 0xcd, 0xeb,
        0xd1, 0x5d, 0x35, 0x25, 0x2c, 0x3f, 0xeb, 0x76, 0xea, 0x1a, 0xaa, 0xd0, 0xed, 0x51, 0x9d,
        0xb2, 0x2a,
    ],
    ptx_sha256: [
        0x77, 0x72, 0xe4, 0xe7, 0x5d, 0x78, 0xa9, 0x91, 0x01, 0x44, 0xca, 0x10, 0x85, 0x51, 0x80,
        0x0f, 0xd4, 0x29, 0x69, 0x55, 0x78, 0x15, 0x40, 0xaf, 0xb6, 0x5f, 0x53, 0xd6, 0x12, 0xd7,
        0xe1, 0xf3,
    ],
    oracle_sha256: [
        0x49, 0xde, 0xa1, 0xee, 0xc7, 0x2f, 0xd7, 0xb8, 0xe2, 0x97, 0x8a, 0x3a, 0xb1, 0xea, 0x03,
        0x96, 0x80, 0x6e, 0x02, 0x10, 0xf2, 0xa0, 0x22, 0x1a, 0xb4, 0x1e, 0x3e, 0x9b, 0x96, 0x0a,
        0xeb, 0x79,
    ],
    compiler: "NVCC12.8.93; SM120; installed Driver595.91.07/13020",
    compiler_flags: "-ptx -std=c++17 -O3 -arch=sm_120 --use_fast_math",
    qualification_receipt: "STRA16400fa6c92/00487c4a-67e2-41d2-9b92-a91c22d680e2; STRA165e8c27aa7",
    comparison: "59 original comparisons161245 exact words plus15 repair cases30336 exact words; attention DOUBLErelativeL1<=1e-5; fixed corpus/profile only, no fullmodel proof",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const QSA_ASSETS: [Asset; 13] = [
    qsa_asset(Operation::QsaSplit),
    qsa_asset(Operation::QsaNormQ),
    qsa_asset(Operation::QsaNormK),
    qsa_asset(Operation::QsaNormIndexQ),
    qsa_asset(Operation::QsaRopeQ),
    qsa_asset(Operation::QsaRopeK),
    qsa_asset(Operation::QsaRopeIndexQ),
    qsa_asset(Operation::QsaIndexAppend),
    qsa_asset(Operation::QsaPackKv),
    qsa_asset(Operation::QsaBlockScores),
    qsa_asset(Operation::QsaBlockTopk),
    qsa_asset(Operation::QsaAttend),
    qsa_asset(Operation::QsaGate),
];
// Fixed L2 row-packet component admission only. Independent literal proof
// does not qualify a whole archive, lossy model quality or serving readiness.
const KAR_PLE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0xea, 0x3a, 0xc1, 0xba, 0xd0, 0x64, 0xec, 0x57, 0x1b, 0x30, 0x63, 0xe9, 0x13, 0x4d, 0x7f,
        0xca, 0x14, 0x4c, 0x4e, 0x8e, 0x8d, 0x61, 0x59, 0x9f, 0x8b, 0x40, 0x0e, 0x1b, 0x90, 0x7d,
        0xec, 0xbb,
    ],
    ptx_sha256: [
        0x03, 0xc9, 0xf6, 0x63, 0x49, 0x5b, 0xea, 0xf1, 0xdd, 0x42, 0x02, 0x5f, 0x14, 0x80, 0x9b,
        0x7b, 0xfb, 0x8c, 0xd7, 0xad, 0x4c, 0x7f, 0xb5, 0x5e, 0x17, 0x3a, 0x79, 0xb1, 0xa9, 0x72,
        0x0c, 0x3b,
    ],
    oracle_sha256: [
        0xc7, 0xb7, 0xc0, 0xf6, 0x71, 0x5b, 0x6e, 0x5c, 0x78, 0xce, 0x80, 0x73, 0x8b, 0xb6, 0x3e,
        0xb9, 0x52, 0x7a, 0x0c, 0x31, 0xb6, 0xdf, 0xb4, 0xfa, 0xd6, 0xc4, 0x92, 0x6f, 0xec, 0x14,
        0x66, 0x7f,
    ],
    compiler: "NVCC12.8.93 NVVM20.0.0 CL-35583870; cached CUDA12.8.1",
    compiler_flags: "-ptx -O3 -arch=sm_120 --ftz=false --prec-div=true --prec-sqrt=true --fmad=true",
    qualification_receipt: "STRA161 SDET7ca247af-161d-4215-9128-f4ba19018b7b; GPUbb8d133b-2286-4b59-8ab0-876c2ca03321; DEV2df2eb3d-7d75-43a4-8019-7583921daf0d",
    comparison: "RTX5090 driver595.91.07: 16unique updates including slot1048575, 67108864 byte sentinels/padding exact; 16reordered/repeated rows x160 F32 words/signzero/subnormal exact; selected literal domain only",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const KAR_PLE_ASSETS: [Asset; 2] = [
    Asset {
        operation: Operation::KarPleScatter,
        ptx: concat!(include_str!("kar_ple_fixed.ptx"), "\0").as_bytes(),
        receipt: KAR_PLE_RECEIPT,
        pin: KAR_PLE_RECEIPT,
    },
    Asset {
        operation: Operation::KarPleDecode,
        ptx: concat!(include_str!("kar_ple_fixed.ptx"), "\0").as_bytes(),
        receipt: KAR_PLE_RECEIPT,
        pin: KAR_PLE_RECEIPT,
    },
];
const MTP_INPUT_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0xcf, 0x3a, 0x6a, 0x8c, 0x5e, 0x6f, 0x96, 0x0f, 0x4f, 0xff, 0x08, 0x86, 0xc3, 0x2b, 0xb9,
        0xbd, 0xc5, 0x99, 0x3e, 0xcd, 0xec, 0x40, 0xec, 0x5a, 0x76, 0x66, 0xcb, 0xf0, 0x3f, 0x0e,
        0x85, 0xbe,
    ],
    ptx_sha256: [
        0xad, 0xa8, 0x7a, 0x1b, 0xd6, 0xff, 0x2f, 0x60, 0x13, 0xd2, 0xbd, 0x64, 0x1a, 0x37, 0x86,
        0xeb, 0x46, 0xb9, 0xc9, 0xfc, 0xf3, 0x58, 0x6c, 0x66, 0x60, 0x9c, 0x8e, 0xee, 0xa4, 0xb1,
        0x07, 0xe8,
    ],
    oracle_sha256: [
        0xa9, 0xf4, 0x7a, 0xa5, 0x83, 0xe6, 0x56, 0x75, 0x7e, 0x4b, 0x81, 0x83, 0x01, 0x43, 0xe0,
        0x5c, 0xac, 0x1a, 0x82, 0x66, 0xfb, 0x22, 0xce, 0xe0, 0x85, 0x66, 0x37, 0x32, 0xd5, 0xc6,
        0x94, 0x8a,
    ],
    compiler: "NVCC12.8.93; installed Driver595.91.07 JIT on RTX5090",
    compiler_flags: "-std=c++17 -O3 -arch=sm_120 --use_fast_math --ftz=true --fmad=true",
    qualification_receipt: "norm9bbd8977-7c77-44af-92f8-d2f366927e93; unchanged broadcast passing subset8dbd0ed3-7535-45e7-8c6d-c995775ab71a",
    comparison: "Six paired norms38400 words0 mismatch; affected guards/unchanged inputs; unchanged broadcast exact; no model qualification",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const MTP_DENSE_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0xd5, 0xe9, 0x26, 0x37, 0xb6, 0x13, 0x88, 0x6f, 0xc4, 0x3c, 0xd4, 0x10, 0xbf, 0x05, 0xbb,
        0x93, 0x8e, 0xa1, 0x3b, 0xa4, 0x18, 0x5c, 0xb3, 0x85, 0x50, 0x76, 0x4b, 0x74, 0x0f, 0xaf,
        0xfc, 0xc3,
    ],
    ptx_sha256: [
        0xe1, 0x1a, 0xc4, 0xde, 0x66, 0xc9, 0x9c, 0x31, 0xec, 0x95, 0x37, 0x27, 0xbd, 0xac, 0x91,
        0xca, 0xc9, 0x7d, 0x58, 0xd8, 0x2a, 0x3d, 0xcb, 0xe0, 0x6e, 0xf4, 0xc6, 0xe8, 0xdc, 0x2a,
        0x4c, 0x66,
    ],
    oracle_sha256: [
        0x42, 0xa5, 0xbe, 0xe1, 0x17, 0xef, 0xdd, 0x03, 0xea, 0xe5, 0xc1, 0x10, 0x68, 0x4f, 0x4e,
        0x71, 0xfb, 0x29, 0x0f, 0xe5, 0x27, 0xdb, 0x26, 0x13, 0x86, 0xc4, 0x37, 0x5c, 0x3f, 0x4f,
        0xa5, 0xba,
    ],
    compiler: "NVCC12.8.93; installed Driver595.91.07 JIT on RTX5090",
    compiler_flags: "-std=c++17 -O3 -arch=sm_120 --fmad=true; FTZfalse; no --use_fast_math",
    qualification_receipt: "e656da6e-c02b-400e-af4f-02cd66cd090e",
    comparison: "24 unique cases; 12 paired73728 exactwords0 mismatch; 12 component refusals; unchanged inputs/cleanup; no model qualification",
    abi_version: 1,
    topology: [N as u32, HC as u32, H as u32],
};
const MTP_INPUT_ASSETS: [Asset; 3] = [
    Asset {
        operation: Operation::MtpEmbeddingNorm,
        ptx: concat!(include_str!("mtp_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_INPUT_RECEIPT,
        pin: MTP_INPUT_RECEIPT,
    },
    Asset {
        operation: Operation::MtpHiddenNorm,
        ptx: concat!(include_str!("mtp_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_INPUT_RECEIPT,
        pin: MTP_INPUT_RECEIPT,
    },
    Asset {
        operation: Operation::MtpBroadcast,
        ptx: concat!(include_str!("mtp_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_INPUT_RECEIPT,
        pin: MTP_INPUT_RECEIPT,
    },
];
const MTP_DENSE_ASSETS: [Asset; 2] = [
    Asset {
        operation: Operation::MtpDenseChunk,
        ptx: concat!(include_str!("mtp_attention_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_DENSE_RECEIPT,
        pin: MTP_DENSE_RECEIPT,
    },
    Asset {
        operation: Operation::MtpDenseMerge,
        ptx: concat!(include_str!("mtp_attention_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_DENSE_RECEIPT,
        pin: MTP_DENSE_RECEIPT,
    },
];
const MTP_GR_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x9a, 0x4e, 0x32, 0x27, 0x3c, 0xd7, 0xbf, 0x24, 0x47, 0x73, 0x44, 0x38, 0xa1, 0x9f, 0x2b,
        0xe9, 0x3a, 0xa3, 0x55, 0xd3, 0x8c, 0xd8, 0x55, 0x3e, 0x9e, 0xd5, 0xae, 0xb9, 0xdb, 0x32,
        0xf6, 0x90,
    ],
    ptx_sha256: [
        0x7a, 0xba, 0x70, 0x01, 0x45, 0xb1, 0x9a, 0x09, 0x1d, 0x1c, 0xa2, 0x77, 0x44, 0x62, 0x01,
        0xff, 0x47, 0x69, 0xba, 0xa3, 0x66, 0xe7, 0xd5, 0xa0, 0x29, 0x4a, 0x91, 0xe7, 0x6b, 0xa6,
        0x09, 0xd4,
    ],
    oracle_sha256: [
        0x6a, 0x55, 0x47, 0xc0, 0xc5, 0x8e, 0x41, 0xe9, 0x64, 0x89, 0x8a, 0x6b, 0x70, 0xb9, 0xa6,
        0xcd, 0xa8, 0xc3, 0xc3, 0xbd, 0x34, 0x62, 0x87, 0x8e, 0xb7, 0x32, 0xe6, 0x15, 0x6d, 0xd1,
        0x48, 0x99,
    ],
    compiler: "NVCC12.8.93/GCC13.3 CUDA12.8.1",
    compiler_flags: "-ptx -std=c++17 -O3 -arch=sm_120 --fmad=true; FTZfalse nofastmath",
    qualification_receipt: "STRA-169 c1367a37-a1f4-4acd-884f-447b77373bc1",
    comparison: "Independent original source paired exact bits; fresh finite+invalid corpus; component-only, no modelquality claim",
    abi_version: 1,
    topology: [2560, 4, 320],
};
const MTP_S2_RECEIPT: Receipt = Receipt {
    version: 1,
    source_sha256: [
        0x3f, 0x0d, 0x9e, 0xea, 0xe8, 0xe4, 0xa5, 0x35, 0x4b, 0xd0, 0x79, 0x01, 0xb0, 0x6a, 0x39,
        0xb4, 0x06, 0x19, 0x07, 0x26, 0x73, 0x0d, 0xba, 0x14, 0xe6, 0xf0, 0x0a, 0x08, 0x15, 0x09,
        0x1e, 0xd5,
    ],
    ptx_sha256: [
        0x0b, 0xf7, 0xb8, 0x12, 0x8c, 0x2d, 0x59, 0x0e, 0x36, 0xc8, 0xc5, 0x55, 0x97, 0xb4, 0xd0,
        0x2f, 0x3c, 0x50, 0x7e, 0x12, 0x0f, 0x3d, 0x09, 0x1c, 0xb3, 0x54, 0xea, 0xee, 0x9e, 0x09,
        0x74, 0xf7,
    ],
    oracle_sha256: [
        0x79, 0x01, 0xa0, 0x8d, 0xce, 0x54, 0xc9, 0x8e, 0xd4, 0x85, 0xd8, 0x9a, 0x52, 0x1d, 0x8a,
        0x42, 0x7b, 0xec, 0xa9, 0xbf, 0xae, 0x9d, 0x76, 0x12, 0xcf, 0x16, 0xc1, 0x61, 0x98, 0x9c,
        0x29, 0x17,
    ],
    compiler: "NVCC12.8.93/GCC13.3 CUDA12.8.1",
    compiler_flags: "-ptx -std=c++17 -O3 -arch=sm_120 --fmad=true; FTZfalse nofastmath",
    qualification_receipt: "STRA-169 e3771ec3-b182-4a28-8df2-9bf745c50686",
    comparison: "Independent original source paired exact bits; fresh finite+invalid corpus; component-only, no modelquality claim",
    abi_version: 1,
    topology: [2560, 4, 320],
};
const MTP_EXTENDED_ASSETS: [Asset; 9] = [
    Asset {
        operation: Operation::MtpGrAttentionDown,
        ptx: concat!(include_str!("mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpGrAttentionUp,
        ptx: concat!(include_str!("mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpGrMlpDown,
        ptx: concat!(include_str!("mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpGrMlpUp,
        ptx: concat!(include_str!("mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpQuant2560,
        ptx: concat!(include_str!("mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpQuant640,
        ptx: concat!(include_str!("mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2GateUp,
        ptx: concat!(include_str!("mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2Down,
        ptx: concat!(include_str!("mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2Swiglu,
        ptx: concat!(include_str!("mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
];
// Exact new full-bank geometry proof; existing tile assets retain their module.
const MTP_S2_FULL_RECEIPT: Receipt = Receipt {
    source_sha256: [
        0x63, 0x49, 0xa3, 0xc3, 0xe1, 0xb4, 0x6e, 0x1e, 0x89, 0x19, 0xaf, 0xfe, 0xb5, 0x60, 0xa7,
        0x0e, 0x23, 0x2a, 0x47, 0xe1, 0x51, 0xc9, 0x0c, 0xc1, 0x77, 0xde, 0xd2, 0x88, 0x84, 0xfb,
        0xfe, 0x12,
    ],
    ptx_sha256: [
        0x43, 0x81, 0x4a, 0x9c, 0x17, 0x9a, 0xba, 0xba, 0x8f, 0xe0, 0xa8, 0x0b, 0x88, 0xa3, 0x15,
        0xbc, 0x94, 0xc4, 0x38, 0xf3, 0x9b, 0x38, 0x42, 0xf4, 0xe4, 0x30, 0x1e, 0x96, 0xa0, 0x32,
        0xf7, 0x8d,
    ],
    qualification_receipt: "STRA-172 f05040fb-af66-4112-84bd-34d4cdcf9eae; independent frozen47d85033; actual log355b310041afd479dd82f96b73fc782e4fd0757e77106c68b544d6d86e98536a",
    comparison: "NEW full-vs40legacy-vsoriginal:115200 exact paired words,18finite/6late/4badIDs; oracle cubin38c0ca6fd0cdd9d9af39f657f407cfbd9df3919747c4e7cf260ed88079061621; helperdfa0f329d9fd40657fd14651866fa92b72d43feb1d4e71e0c877f29eebd10a17; ELFa50c4361380a1ae7f0fda14cf590068ecd565fb15ca0bd6c7b9239c61b0e51eb; corpus723d44b9a561198b59db508926d7897cfb807c308d7de33e3f9469eab7613dea; component-only,no fullmodel/performance claim",
    ..MTP_S2_RECEIPT
};
const MTP_S2_FULL_ASSETS: [Asset; 2] = [
    Asset {
        operation: Operation::MtpS2GateUpFull,
        ptx: concat!(include_str!("mtp_s2_full_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_FULL_RECEIPT,
        pin: MTP_S2_FULL_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2DownFull,
        ptx: concat!(include_str!("mtp_s2_full_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_FULL_RECEIPT,
        pin: MTP_S2_FULL_RECEIPT,
    },
];

struct Storage {
    addresses: [u64; 9],
    rows: u32,
    columns: u32,
    epsilon: f32,
    integer: u32,
    parameters: [*mut c_void; 10],
}
pub(super) struct Arguments {
    storage: NonNull<Storage>,
    layout: Layout,
    operation: Operation,
    #[cfg(test)]
    drop_observer: Option<std::rc::Rc<std::cell::Cell<usize>>>,
}
#[cfg(test)]
mod tests {
    #[test]
    fn full_s2_expert_scalar_and_fixed_bank_abi() {
        for (operation, q, scales, out, name) in [
            (
                Operation::MtpS2GateUpFull,
                2720,
                320,
                5120,
                c"leleka_mtp_s2_gate_up_full",
            ),
            (
                Operation::MtpS2DownFull,
                680,
                80,
                10240,
                c"leleka_mtp_s2_down_full",
            ),
        ] {
            for expert in [0, 257, 511] {
                let layout = mtp_s2_full_layout(operation, expert).unwrap();
                assert_eq!(layout.bytes[..4], [707_788_800, q, scales, out]);
                assert_eq!(layout.align[..4], [8, 4, 4, 4]);
                assert_eq!(
                    (layout.count, layout.outputs, layout.grid, layout.block),
                    (4, 8, 40, 256)
                );
                assert_eq!(
                    (layout.grid_y, layout.grid_z, layout.shared_bytes),
                    (1, 1, 0)
                );
                assert_eq!(layout.integer, Some((expert, 1)));
                assert_eq!(operation.entry(), name);
                let handles = [11, 22, 33, 44, 0, 0, 0, 0, 0].map(ffi::BufferHandle::synthetic);
                let mut args = Arguments::with_layout(operation, layout, handles, 0.0);
                let table = args.parameters();
                // SAFETY: these initialized raw-owned scalar fields are live;
                // the pointer table is inspected only before driver execution.
                unsafe {
                    assert_eq!(*(*table).cast::<u64>(), 11);
                    assert_eq!(*(*table.add(1)).cast::<u32>(), expert);
                    for (i, value) in [22u64, 33, 44].into_iter().enumerate() {
                        assert_eq!(*(*table.add(i + 2)).cast::<u64>(), value);
                    }
                    assert!((*table.add(5)).is_null());
                }
            }
            for expert in [512, u32::MAX] {
                assert!(matches!(
                    mtp_s2_full_layout(operation, expert),
                    Err(Error::InvalidQwenShape)
                ));
            }
        }
    }

    #[test]
    fn mtp_new_nine_pointer_owner_and_scaled_packets() {
        for (operation, count) in [
            (Operation::MtpGrMlpDown, 9),
            (Operation::MtpGrMlpUp, 9),
            (Operation::MtpS2GateUp, 5),
            (Operation::MtpQuant2560, 3),
            (Operation::MtpQuant640, 3),
        ] {
            let asset = asset(operation).unwrap();
            asset.validate(operation).unwrap();
            let layout = operation.layout();
            assert_eq!(layout.count, count);
            let handles =
                std::array::from_fn(|i| ffi::BufferHandle::synthetic((i as u64 + 1) * 0x1000000));
            let owner = Arguments::with_layout(operation, layout, handles, 0.0);
            let mut moved = std::hint::black_box(vec![owner]).pop().unwrap();
            let table = moved.parameters();
            // SAFETY: every pointer belongs to the same live, immovable storage.
            unsafe {
                for (i, handle) in handles.iter().enumerate().take(count) {
                    assert_eq!(*(*table.add(i)).cast::<u64>(), handle.qwen_address());
                }
                assert!((*table.add(count)).is_null());
            }
        }
        assert_eq!(
            &Operation::MtpQuant2560.layout().bytes[..3],
            &[10240, 2720, 320]
        );
        assert_eq!(
            &Operation::MtpQuant640.layout().bytes[..3],
            &[2560, 680, 80]
        );
        assert_eq!(Operation::MtpGrMlpDown.layout().outputs, 0b111000000);
        assert_eq!(Operation::MtpGrMlpUp.layout().outputs, 0b110000000);
    }
    use super::*;

    #[test]
    fn gr_saturation_asset_requires_exact_independent_qualification_and_bytes() {
        assert_eq!(
            sha256(include_bytes!("offline_gr_kernel.cu")),
            GR_RECEIPT.source_sha256
        );
        for operation in [
            Operation::Norm,
            Operation::DownSilu,
            Operation::LayerGate,
            Operation::FinalGate,
            Operation::InjectResidual,
        ] {
            let admitted = asset(operation).expect("independently reviewed GR asset");
            assert_eq!(admitted.validate(operation), Ok(()));
            assert_eq!(admitted.receipt, GR_RECEIPT);
            let mut bad = GR_RECEIPT;
            bad.ptx_sha256[0] ^= 1;
            let corrupted = Asset {
                operation,
                ptx: admitted.ptx,
                receipt: bad,
                pin: bad,
            };
            assert_eq!(
                corrupted.validate(operation),
                Err(Error::UnsupportedQwenOperation)
            );
        }
    }

    #[test]
    fn kar_ple_qualified_receipt_matches_frozen_source_and_ptx() {
        assert_eq!(
            sha256(include_bytes!("offline_kar_ple_kernel.cu")),
            KAR_PLE_RECEIPT.source_sha256
        );
        assert_eq!(
            sha256(include_bytes!("kar_ple_fixed.ptx")),
            KAR_PLE_RECEIPT.ptx_sha256
        );
        assert_eq!(
            KAR_PLE_RECEIPT.qualification_receipt,
            "STRA161 SDET7ca247af-161d-4215-9128-f4ba19018b7b; GPUbb8d133b-2286-4b59-8ab0-876c2ca03321; DEV2df2eb3d-7d75-43a4-8019-7583921daf0d"
        );
        for op in [Operation::KarPleScatter, Operation::KarPleDecode] {
            let admitted = asset(op).unwrap();
            assert_eq!(admitted.receipt, KAR_PLE_RECEIPT);
            admitted.validate(op).unwrap();
            assert!(
                std::str::from_utf8(admitted.ptx)
                    .unwrap()
                    .contains(op.entry().to_str().unwrap())
            );
        }
    }

    #[test]
    fn kar_ple_fixed_abi_and_boundary_refusals() {
        for (op, value, entry, bytes, align, outputs, grid, block, scalar_index) in [
            (
                Operation::KarPleScatter,
                16,
                c"leleka_kar_ple_scatter",
                vec![67_108_864, 896],
                vec![1, 4],
                1,
                16,
                64,
                2,
            ),
            (
                Operation::KarPleDecode,
                65_535,
                c"leleka_kar_ple_decode",
                vec![67_108_864, 64, 524_280, 10_240],
                vec![1, 4, 2, 4],
                8,
                16,
                256,
                4,
            ),
        ] {
            let layout = kar_ple_layout(op, value).unwrap();
            assert_eq!(op.entry(), entry);
            assert_eq!(&layout.bytes[..layout.count], bytes);
            assert_eq!(&layout.align[..layout.count], align);
            assert_eq!(
                (layout.outputs, layout.grid, layout.block),
                (outputs, grid, block)
            );
            assert_eq!(
                (
                    layout.grid_y,
                    layout.grid_z,
                    layout.block_y,
                    layout.shared_bytes
                ),
                (1, 1, 1, 0)
            );
            assert_eq!(layout.integer, Some((value, scalar_index)));
            asset(op)
                .expect("qualified fixed KAR entry")
                .validate(op)
                .unwrap();
            let addresses = [101u64, 202, 303, 404, 505, 606, 707, 808, 0];
            let args = Arguments::with_layout(
                op,
                layout,
                addresses.map(ffi::BufferHandle::synthetic),
                0.0,
            );
            let mut moved = std::hint::black_box(args);
            let table = moved.parameters();
            // SAFETY: the private raw-owned table is live, and this frozen ABI
            // contains exactly its buffer addresses followed by one u32.
            unsafe {
                for (i, address) in addresses.iter().enumerate().take(layout.count) {
                    assert_eq!(*(*table.add(i)).cast::<u64>(), *address);
                }
                assert_eq!(*(*table.add(scalar_index)).cast::<u32>(), value);
                assert!((*table.add(scalar_index + 1)).is_null());
            }
        }
        for (op, maximum) in [
            (Operation::KarPleScatter, 16),
            (Operation::KarPleDecode, 65_535),
        ] {
            assert!(kar_ple_layout(op, 1).is_ok());
            assert!(kar_ple_layout(op, maximum).is_ok());
            for invalid in [0, maximum + 1, u32::MAX] {
                assert!(matches!(
                    kar_ple_layout(op, invalid),
                    Err(Error::InvalidQwenShape)
                ));
            }
        }
        assert!(matches!(
            kar_ple_layout(Operation::Norm, 1),
            Err(Error::InvalidQwenShape)
        ));
    }
    #[test]
    fn qsa_new_literal_abi_scalar_order_and_geometry() {
        // Independently frozen producer ABI, STRA-172 AD10; no candidate PTX.
        for (operation, entry, bytes, outputs, grid, grid_y, shared, index) in [
            (
                Operation::QsaSplit,
                c"leleka_qsa_split_q_gate",
                vec![49152, 24576, 24576],
                6,
                24,
                1,
                0,
                None,
            ),
            (
                Operation::QsaNormQ,
                c"leleka_qsa_norm_q",
                vec![24576, 1024, 24576],
                4,
                24,
                1,
                0,
                None,
            ),
            (
                Operation::QsaNormK,
                c"leleka_qsa_norm_k",
                vec![2048, 1024, 2048],
                4,
                2,
                1,
                0,
                None,
            ),
            (
                Operation::QsaNormIndexQ,
                c"leleka_qsa_norm_index_q",
                vec![2048, 512, 2048],
                4,
                4,
                1,
                0,
                None,
            ),
            (
                Operation::QsaRopeQ,
                c"leleka_qsa_rope_q",
                vec![24576, 24576],
                2,
                1,
                24,
                0,
                Some(1),
            ),
            (
                Operation::QsaRopeK,
                c"leleka_qsa_rope_k",
                vec![2048, 2048],
                2,
                1,
                2,
                0,
                Some(1),
            ),
            (
                Operation::QsaRopeIndexQ,
                c"leleka_qsa_rope_index_q",
                vec![2048, 2048],
                2,
                1,
                4,
                0,
                Some(1),
            ),
            (
                Operation::QsaIndexAppend,
                c"leleka_qsa_index_append",
                vec![512, 512, 2048, 2560],
                8,
                1,
                1,
                0,
                Some(4),
            ),
            (
                Operation::QsaPackKv,
                c"leleka_qsa_pack_kv",
                vec![2048, 2048, 1024, 1024],
                12,
                2,
                1,
                0,
                None,
            ),
            (
                Operation::QsaBlockScores,
                c"leleka_qsa_block_scores",
                vec![1024, 512, 2048, 8],
                8,
                256,
                1,
                0,
                Some(4),
            ),
            (
                Operation::QsaBlockTopk,
                c"leleka_qsa_block_topk",
                vec![8, 8204],
                2,
                1,
                1,
                0,
                Some(2),
            ),
            (
                Operation::QsaAttend,
                c"leleka_qsa_attend",
                vec![24576, 3072, 3072, 24576],
                8,
                24,
                1,
                8332,
                Some(4),
            ),
            (
                Operation::QsaGate,
                c"leleka_qsa_gate_f32",
                vec![24576, 24576, 24576],
                4,
                24,
                1,
                0,
                None,
            ),
        ] {
            let layout = qsa_layout(operation, 3).unwrap();
            assert_eq!(operation.entry(), entry);
            assert_eq!(&layout.bytes[..layout.count], bytes);
            assert_eq!(
                (
                    layout.outputs,
                    layout.grid,
                    layout.grid_y,
                    layout.grid_z,
                    layout.block,
                    layout.block_y,
                    layout.shared_bytes
                ),
                (outputs, grid, grid_y, 1, 256, 1, shared)
            );
            assert_eq!(layout.integer, index.map(|i| (3, i)));
            asset(operation)
                .expect("qualified fixed QSA asset")
                .validate(operation)
                .unwrap();
            let addresses = [101, 202, 303, 404, 505, 606, 707, 808, 0];
            let handles = addresses.map(ffi::BufferHandle::synthetic);
            let arguments = Arguments::with_layout(operation, layout, handles, 0.0);
            // Move the raw allocation owner, then read its initialized fields;
            // no Box ownership/reborrow is introduced after pointer formation.
            let mut moved = std::hint::black_box(arguments);
            let table = moved.parameters();
            // SAFETY: table points into one live raw-owned allocation, exact
            // parameter types/order are the independent frozen ABI above.
            unsafe {
                for (i, address) in addresses.iter().take(bytes.len()).enumerate() {
                    let slot = i + usize::from(index.is_some_and(|j| j <= i));
                    assert_eq!(*(*table.add(slot)).cast::<u64>(), *address);
                }
                if let Some(i) = index {
                    assert_eq!(*(*table.add(i)).cast::<u32>(), 3);
                }
                assert!((*table.add(bytes.len() + usize::from(index.is_some()))).is_null());
            }
            for (i, alignment) in layout.align.iter().take(layout.count).enumerate() {
                let packed = (operation == Operation::QsaPackKv && i >= 2)
                    || (operation == Operation::QsaAttend && (i == 1 || i == 2));
                assert_eq!(*alignment, if packed { 2 } else { 4 });
            }
        }
        assert_eq!(OPERATIONS.len(), 58);
        for operation in OPERATIONS.into_iter().filter(|op| {
            !QSA_OPERATIONS.contains(op)
                && !matches!(
                    op,
                    Operation::KarPleScatter
                        | Operation::KarPleDecode
                        | Operation::MtpDenseChunk
                        | Operation::MtpDenseMerge
                        | Operation::MtpS2GateUpFull
                        | Operation::MtpS2DownFull
                )
        }) {
            let old = operation.layout();
            assert_eq!((old.grid_y, old.shared_bytes, old.integer), (1, 0, None));
        }
    }

    #[test]
    fn qsa_new_position_block_boundaries_and_attention_width_refusals() {
        // Literal causal/block boundaries, including one past the context.
        for (position, pooled, scores) in [
            (0, 512, 4),
            (2, 512, 4),
            (3, 1024, 8),
            (4, 1024, 8),
            (2047, 262656, 2052),
            (262143, 33554944, 262148),
            // the lifted context ceiling: 131073 pooled rows of 512 bytes, 4 score bytes each
            (262144, 33554944, 262148),
            (524287, 67109376, 524292),
        ] {
            let score = qsa_layout(Operation::QsaBlockScores, position).unwrap();
            assert_eq!((score.bytes[0], score.bytes[3]), (pooled, scores));
            let ids = qsa_layout(Operation::QsaBlockTopk, position).unwrap();
            assert_eq!((ids.bytes[0], ids.bytes[1]), (scores, 8204));
            assert_eq!(score.integer, Some((position, 4)));
        }
        for operation in QSA_OPERATIONS
            .into_iter()
            .filter(|op| *op != Operation::QsaAttend)
        {
            assert!(qsa_layout(operation, 262143).is_ok());
            assert!(qsa_layout(operation, 262144).is_ok());
            assert!(qsa_layout(operation, crate::MAX_CONTEXT_CELLS as u32 - 1).is_ok());
            for position in [crate::MAX_CONTEXT_CELLS as u32, u32::MAX] {
                assert!(matches!(
                    qsa_layout(operation, position),
                    Err(Error::InvalidQwenShape)
                ));
            }
        }
        for (width, extent) in [(1, 1024), (2051, 2100224)] {
            let layout = qsa_layout(Operation::QsaAttend, width).unwrap();
            assert_eq!((layout.bytes[1], layout.bytes[2]), (extent, extent));
            assert_eq!(layout.integer, Some((width, 4)));
        }
        for width in [0, 2052, u32::MAX] {
            assert!(matches!(
                qsa_layout(Operation::QsaAttend, width),
                Err(Error::InvalidQwenShape)
            ));
        }
        assert!(matches!(
            qsa_layout(Operation::Norm, 0),
            Err(Error::InvalidQwenShape)
        ));
    }

    #[test]
    fn moe_fixed_pointer_abi_extents_and_qualified_receipts() {
        // Literal expectations come from STRA-167 AD v1 / STRA-172 AD v8.
        for (operation, entry, bytes, align, count, outputs, grid) in [
            (
                Operation::MoeSwiglu,
                c"leleka_moe_swiglu_f32",
                [2560, 2560, 2560, 0],
                [4, 4, 4, 4],
                3,
                4,
                3,
            ),
            (
                Operation::MoeSharedScalar,
                c"leleka_moe_shared_gate_f32_bf16",
                [10240, 5120, 4, 0],
                [4, 2, 4, 4],
                3,
                4,
                1,
            ),
            (
                Operation::MoeSharedScale,
                c"leleka_moe_scale_shared_f32",
                [10240, 4, 10240, 0],
                [4, 4, 4, 4],
                3,
                4,
                10,
            ),
            (
                Operation::MoeCombine,
                c"leleka_moe_combine_f32",
                [102400, 40, 10240, 10240],
                [4, 4, 4, 4],
                4,
                8,
                10,
            ),
        ] {
            let layout = operation.layout();
            assert_eq!(operation.entry(), entry);
            assert_eq!(layout.bytes[..4], bytes);
            assert_eq!(layout.align[..4], align);
            assert_eq!((layout.count, layout.outputs), (count, outputs));
            assert_eq!(
                (layout.grid, layout.grid_z, layout.block, layout.block_y),
                (grid, 1, 256, 1)
            );
            assert!(!layout.projection);
            assert!(!operation.has_epsilon());
            let qualified = asset(operation).expect("frozen167 qualified component");
            qualified.validate(operation).unwrap();
            assert_eq!(qualified.receipt, MOE_RECEIPT);
            let handles =
                [101, 202, 303, 404, 505, 606, 707, 808, 0].map(ffi::BufferHandle::synthetic);
            let mut arguments = Arguments::new(operation, handles, 0.0);
            let parameters = arguments.parameters();
            // SAFETY: inspect only live initialized pointer-table fields.
            unsafe {
                for (index, expected) in [101u64, 202, 303, 404].iter().take(count).enumerate() {
                    assert_eq!(*(*parameters.add(index)).cast::<u64>(), *expected);
                }
                assert!((*parameters.add(count)).is_null());
            }
        }
        assert_eq!(OPERATIONS.len(), 58);
    }

    #[test]
    fn qwen_hash_known_vectors_and_padding_boundaries() {
        let hex = |bytes: &[u8]| {
            sha256(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        assert_eq!(
            hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
    #[test]
    fn qwen_raw_abi_remains_stable_after_moves() {
        for op in OPERATIONS {
            let handles = [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic);
            let args = Arguments::new(op, handles, 1e-6);
            let pointer = args.storage.as_ptr();
            let mut moved = vec![args].pop().unwrap();
            let churn: Vec<_> = (0..64).map(|_| Box::new([0xdeadu64; 16])).collect();
            std::hint::black_box(churn);
            assert_eq!(pointer, moved.storage.as_ptr());
            let layout = op.layout();
            let table = moved.parameters();
            // SAFETY: read exactly the live owner's initialized scalar fields;
            // private ABI pointer table is valid across the owner moves above.
            unsafe {
                for (i, expected) in [11u64, 22, 33, 44, 55, 66, 77, 88, 0]
                    .iter()
                    .enumerate()
                    .take(layout.count)
                {
                    let slot = i + usize::from(layout.integer.is_some_and(|(_, index)| index <= i));
                    assert_eq!(*(*table.add(slot)).cast::<u64>(), *expected);
                }
                if let Some((value, index)) = layout.integer {
                    assert_eq!(*(*table.add(index)).cast::<u32>(), value);
                }
                if op == Operation::MtpDenseChunk {
                    assert_eq!(*(*table.add(6)).cast::<u32>(), layout.rows);
                    assert_eq!(*(*table.add(7)).cast::<u32>(), layout.columns);
                } else if layout.projection {
                    assert_eq!(*(*table.add(3)).cast::<u32>(), layout.rows);
                    assert_eq!(*(*table.add(4)).cast::<u32>(), layout.columns);
                } else if op.has_epsilon() {
                    assert_eq!(
                        (*(*table.add(layout.count)).cast::<f32>()).to_bits(),
                        1e-6f32.to_bits()
                    );
                }
            }
        }
    }
    #[test]
    fn qwen_router_has_exact_three_pointer_abi_and_32_by_8_geometry() {
        let op = Operation::RouteTop10;
        let layout = op.layout();
        assert_eq!(op.entry(), c"leleka_moe_route_top10");
        assert_eq!(layout.bytes, [2048, 40, 40, 0, 0, 0, 0, 0, 0]);
        assert_eq!((layout.grid, layout.block, layout.block_y), (1, 32, 8));
        assert_eq!(layout.count, 3);
        assert!(!layout.projection);
        let mut args = Arguments::new(
            op,
            [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic),
            0.0,
        );
        let parameters = args.parameters();
        // SAFETY: read the initialized private table while its owner is live.
        // The exact router ABI has no hidden scalar/status/count arguments.
        unsafe {
            assert!((*parameters.add(3)).is_null());
            assert!((*parameters.add(4)).is_null());
        }
        let admitted = asset(op).expect("independently qualified router component");
        assert_eq!(admitted.validate(op), Ok(()));
        assert_eq!(
            admitted.receipt.qualification_receipt,
            "STRA-166 b31a40ef-50b1-4ece-8d9d-1467c1feb388"
        );
    }

    #[test]
    fn qwen_ple_fixed_geometry_has_pointer_only_abi_and_exact_component_receipt() {
        // Expectations are the independently frozen STRA-161/172 contract.
        for (op, entry, bytes, outputs, grid) in [
            (
                Operation::PleValue,
                c"leleka_ple_value_bf16_f32",
                vec![10240, 327680, 256],
                4,
                1,
            ),
            (
                Operation::PleNorm,
                c"leleka_ple_grouped_norm_f32",
                vec![40960, 40960, 40960],
                4,
                4,
            ),
            (
                Operation::PleGate,
                c"leleka_ple_signed_gate_f32",
                vec![40960, 40960, 16],
                4,
                4,
            ),
            (
                Operation::PleBroadcast,
                c"leleka_ple_broadcast_f32",
                vec![10240, 16, 40960],
                4,
                40,
            ),
            (
                Operation::PleConv,
                c"leleka_ple_conv_history_f32",
                vec![368640, 40960, 81920, 40960, 368640],
                24,
                40,
            ),
            (
                Operation::PleResidual,
                c"leleka_ple_residual_f32",
                vec![40960, 40960, 40960, 40960],
                8,
                40,
            ),
        ] {
            let layout = op.layout();
            assert_eq!(op.entry(), entry);
            assert_eq!(layout.count, bytes.len());
            assert_eq!(layout.bytes[..layout.count], bytes);
            assert!(layout.bytes[layout.count..].iter().all(|b| *b == 0));
            assert_eq!(layout.outputs, outputs);
            assert_eq!(
                (layout.grid, layout.grid_z, layout.block, layout.block_y),
                (grid, 1, 256, 1)
            );
            assert!(!layout.projection && !op.has_epsilon());
            for i in 0..layout.count {
                let expected = if (op == Operation::PleValue && i == 1)
                    || (op == Operation::PleConv && i == 2)
                {
                    2
                } else {
                    4
                };
                assert_eq!(layout.align[i], expected);
            }
            let mut args = Arguments::new(
                op,
                [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic),
                0.0,
            );
            let pointers = args.parameters();
            // SAFETY: table storage belongs to live args. These fixed entries
            // have no scalar or hidden shape arguments after their pointers.
            unsafe {
                for i in layout.count..9 {
                    assert!((*pointers.add(i)).is_null());
                }
            }
            let admitted = asset(op).expect("independently reviewed PLE component");
            assert_eq!(admitted.validate(op), Ok(()));
            assert_eq!(
                admitted.receipt.qualification_receipt,
                "STRA-161 ada1a470-76ad-47af-a326-e388ae592d51"
            );
            // A self-consistent forged pin still cannot admit different bytes.
            let mut bad = admitted.receipt;
            bad.ptx_sha256[0] ^= 1;
            let corrupt = Asset {
                operation: op,
                ptx: admitted.ptx,
                receipt: bad,
                pin: bad,
            };
            assert_eq!(corrupt.validate(op), Err(Error::UnsupportedQwenOperation));
        }
    }
    #[test]
    fn mtp_new_qualified_assets_and_fixed_dense_scalar_abi() {
        for operation in [
            Operation::MtpEmbeddingNorm,
            Operation::MtpHiddenNorm,
            Operation::MtpBroadcast,
            Operation::MtpDenseChunk,
            Operation::MtpDenseMerge,
        ] {
            let asset = asset(operation).unwrap();
            asset.validate(operation).unwrap();
            // A caller who modifies both the metadata and its duplicate pin
            // still cannot admit different executable bytes.
            let mut forged = Asset {
                operation,
                ptx: asset.ptx,
                receipt: asset.receipt,
                pin: asset.pin,
            };
            forged.receipt.ptx_sha256[0] ^= 1;
            forged.pin = forged.receipt;
            assert_eq!(
                forged.validate(operation),
                Err(Error::UnsupportedQwenOperation)
            );
        }
        for (position, width, chunks) in [
            (0, 1, 1),
            (63, 64, 1),
            (64, 65, 2),
            (32767, 32768, 512),
            (262143, 32768, 512),
        ] {
            let layout = mtp_dense_layout(Operation::MtpDenseChunk, position).unwrap();
            assert_eq!(
                (layout.rows, layout.columns, layout.grid, layout.grid_y),
                (width, chunks, chunks, 2)
            );
            assert_eq!(
                (layout.bytes[1], layout.bytes[3], layout.bytes[4]),
                (
                    width as usize * 1024,
                    chunks as usize * 24576,
                    chunks as usize * 96
                )
            );
            let handles = [11, 22, 33, 44, 55, 66, 77, 88, 0].map(ffi::BufferHandle::synthetic);
            let owner = Arguments::with_layout(Operation::MtpDenseChunk, layout, handles, 0.0);
            let mut moved = std::hint::black_box(vec![owner]).pop().unwrap();
            let table = moved.parameters();
            // SAFETY: exact initialized fields in one live stable ABI owner.
            unsafe {
                for (i, address) in [11u64, 22, 33, 44, 55, 66].iter().enumerate() {
                    assert_eq!(*(*table.add(i)).cast::<u64>(), *address);
                }
                assert_eq!(*(*table.add(6)).cast::<u32>(), width);
                assert_eq!(*(*table.add(7)).cast::<u32>(), chunks);
                assert!((*table.add(8)).is_null());
            }
            let merge = mtp_dense_layout(Operation::MtpDenseMerge, position).unwrap();
            assert_eq!(merge.integer, Some((chunks, 4)));
            assert_eq!((merge.grid, merge.block, merge.outputs), (24, 256, 8));
        }
        for position in [crate::MAX_CONTEXT_CELLS as u32, u32::MAX] {
            assert_eq!(
                mtp_dense_layout(Operation::MtpDenseChunk, position).err(),
                Some(Error::InvalidQwenShape)
            );
        }
        assert_eq!(
            mtp_dense_layout(Operation::Norm, 0).err(),
            Some(Error::InvalidQwenShape)
        );
    }
}

mod impl_operation;
mod mtp_s2_full_layout_fn;
#[allow(unused_imports)]
pub(super) use mtp_s2_full_layout_fn::mtp_s2_full_layout;
#[allow(unused_imports)]
use mtp_s2_full_layout_fn::mtp_extended_layout;
#[allow(unused_imports)]
use mtp_s2_full_layout_fn::mtp_input_layout;
#[allow(unused_imports)]
pub(super) use mtp_s2_full_layout_fn::mtp_dense_layout;
mod qsa_layout_fn;
#[allow(unused_imports)]
pub(super) use qsa_layout_fn::qsa_layout;
#[allow(unused_imports)]
use qsa_layout_fn::ple_layout;
#[allow(unused_imports)]
use qsa_layout_fn::moe_layout;
#[allow(unused_imports)]
use qsa_layout_fn::gdn_layout;
mod impl_operation_2;
#[allow(unused_imports)]
pub(super) use impl_operation_2::kar_ple_layout;
#[allow(unused_imports)]
pub(super) use impl_operation_2::bf16_layout;
#[allow(unused_imports)]
use impl_operation_2::inspect_ptx;
#[allow(unused_imports)]
use impl_operation_2::ple_asset;
#[allow(unused_imports)]
use impl_operation_2::gr_asset;
#[allow(unused_imports)]
use impl_operation_2::gdn_asset;
#[allow(unused_imports)]
use impl_operation_2::moe_asset;
#[allow(unused_imports)]
use impl_operation_2::qsa_asset;
mod asset_fn;
#[allow(unused_imports)]
pub(super) use asset_fn::asset;
#[allow(unused_imports)]
pub(crate) use asset_fn::sha256;
mod mock_asset_fn;
#[cfg(test)]
#[allow(unused_imports)]
pub(super) use mock_asset_fn::mock_asset;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[allow(unused_imports)]
pub(crate) use mock_asset_fn::q6_batch_preview_ptx;
#[allow(unused_imports)]
pub(super) use mock_asset_fn::gr_batch_preview_ptx;
