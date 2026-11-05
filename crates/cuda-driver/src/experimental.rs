//! Pure, platform-independent half of the EXPERIMENTAL Strata closed programs: the opt-in switches, the six
//! programs (literal ports of `kv_q4.cu`, `kv_q8.cu`, `kv_stream.cu`, `keyless.cu`, `qsa_decode_attn.cu` and
//! `cvec.cu`), their fixed entry/argument signatures, launch geometry and admission rules, the error type and the
//! fail-closed PTX pins. Nothing here touches CUDA, so it is unit-tested on any host. The Linux-gated driver half
//! is `experimental_gpu`; the CPU specifications are in `leleka-experimental-ref`.
//!
//! Every mode is OFF by default and named: [`OptIn::default`] enables nothing, and a program refuses to open
//! ([`ExperimentalError::NotEnabled`]) unless one of the modes that need it was explicitly enabled, then refuses
//! again ([`ExperimentalError::Unpinned`]) while its PTX pin is zero or does not match the bytes.
//!
//! STATUS: the six PTX assets were compiled with nvcc 13.2.86 and sealed on 2026-10-15; every PTX digest below
//! matches the checked-in bytes, and [`admit_ptx`] still refuses any zero pin, malformed bytes or digest mismatch.
//! On 2026-11-03 the `.cu` of four programs ([`PENDING_RESEAL`]) was re-synced to the upstream Original (Strata pin
//! `41cf05a0`, `docs/experiments/2026-10-14-experimental-modes-port.md`, "Re-sync") on a host without nvcc: their
//! PTX was not rebuilt, so `source_sha256` still names the previous source and [`admit`] refuses those programs
//! ([`source_is_sealed`]) until the server reseals them. Loading on a GPU is verified separately by the host
//! smokes; no numerical claim is made here.

use crate::{Context, Error, qwen_ffi};
use leleka_experimental_ref::{cvec, keyless, kv_q8, layout::QsaShapes, q4_0};
use std::{ffi::CStr, fmt};

// ------------------------------------------------------------------------------------------------- modes

/// An explicitly named experimental mode. The name is what an operator types and what the digest mixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// `--kv q4_0`: both K and V as 18-byte `block_q4_0` blocks, queries and outputs through the FWHT. Lossy.
    KvQ40,
    /// `--kv k8v4`: INT8 keys, Q4_0 values. Lossy; not streamable.
    KvK8V4,
    /// `STRATA_KV_ROT=1`: INT8 K/V through the orthonormal FWHT-256. Lossy.
    KvRotatedInt8,
    /// `STRATA_KEYLESS_ROUTING=<artifact>`: V-only INT8 cache, keys rebuilt by RoPE, per-head query routing.
    KeylessVOnly,
    /// `--kv-resident N` (and its ring): KV pages stream between pinned host memory and a VRAM slot pool.
    KvStreamed,
    /// `--control-vector`: steering vectors applied to the residual stream. Changes the model's outputs.
    ControlVectors,
}

/// The set of explicitly enabled experimental modes. `Default` is all-off; nothing in the engine turns a mode
/// on except an operator's explicit request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OptIn {
    bits: u8,
}

// ----------------------------------------------------------------------------------------------- programs

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Program {
    /// `kv_q4.cu`: FWHT-256 plus Q4_0 append (step, batched) and gather.
    KvQ4 = 0,
    /// `kv_q8.cu`: INT8 append (K+V, K8V4's K, or V-only) and gather.
    KvQ8 = 1,
    /// `kv_stream.cu`: CLOCK residency resolver, block copy, ring table.
    KvStream = 2,
    /// `keyless.cu`: per-head query routing.
    Keyless = 3,
    /// `qsa_decode_attn.cu` modes 2/3/4 and the merge.
    QsaAttn = 4,
    /// `cvec.cu`: control-vector application.
    Cvec = 5,
}

macro_rules! ptx_asset {
    ($name:ident, $file:literal) => {
        /// Frozen-asset bytes plus the single ABI NUL, like every other fixed asset.
        pub static $name: &[u8] = concat!(include_str!($file), "\0").as_bytes();
    };
}
ptx_asset!(KV_Q4_PTX, "experimental_kv_q4.ptx");
ptx_asset!(KV_Q8_PTX, "experimental_kv_q8.ptx");
ptx_asset!(KV_STREAM_PTX, "experimental_kv_stream.ptx");
ptx_asset!(KEYLESS_PTX, "experimental_keyless.ptx");
ptx_asset!(QSA_ATTN_PTX, "experimental_qsa_attn.ptx");
ptx_asset!(CVEC_PTX, "experimental_cvec.ptx");

// ------------------------------------------------------------------------------------------------- errors

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExperimentalError {
    /// Argument or geometry rejected before any driver use.
    Invalid(&'static str),
    /// No enabled experimental mode needs this program.
    NotEnabled(&'static str),
    /// The PTX asset is not pinned (all-zero digests), its bytes differ, or it was sealed from an older source than
    /// the checked-in `.cu` ([`source_is_sealed`]).
    Unpinned(&'static str),
    Driver(Error),
}
pub type Result<T> = std::result::Result<T, ExperimentalError>;

// --------------------------------------------------------------------------------------------------- pins

/// Producer pin for one offline-compiled asset. Computing a hash is not qualification; only Root freezes real
/// values after a GPU smoke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtxPin {
    pub source_sha256: [u8; 32],
    /// SHA-256 of the PTX file bytes excluding the terminating NUL.
    pub ptx_sha256: [u8; 32],
}
/// TODO-ROOT: freeze each after `nvcc` builds the matching `.cu` and the `#[ignore]d` GPU smoke passes.
pub const PINS: [PtxPin; 6] = [
    PtxPin {
        source_sha256: [
            75, 46, 214, 128, 8, 243, 170, 135, 173, 241, 68, 92, 96, 139, 174, 228, 67, 154, 12,
            164, 18, 19, 172, 46, 40, 10, 112, 232, 132, 72, 180, 32,
        ],
        ptx_sha256: [
            116, 102, 91, 1, 111, 222, 157, 196, 245, 10, 54, 230, 44, 191, 46, 87, 140, 115, 94,
            72, 227, 190, 81, 183, 7, 52, 233, 229, 57, 66, 205, 231,
        ],
    },
    PtxPin {
        source_sha256: [
            147, 164, 86, 148, 37, 12, 28, 154, 190, 203, 55, 41, 64, 186, 82, 225, 88, 136, 123,
            203, 234, 88, 19, 50, 21, 145, 14, 38, 169, 106, 113, 116,
        ],
        ptx_sha256: [
            67, 195, 8, 150, 8, 48, 131, 62, 41, 50, 153, 7, 226, 123, 229, 32, 62, 243, 188, 137,
            204, 125, 10, 145, 118, 39, 13, 193, 135, 50, 214, 0,
        ],
    },
    PtxPin {
        source_sha256: [
            171, 135, 59, 249, 57, 245, 35, 80, 35, 221, 146, 215, 6, 200, 129, 74, 183, 143, 149,
            90, 177, 94, 18, 147, 184, 224, 185, 108, 170, 92, 193, 83,
        ],
        ptx_sha256: [
            79, 113, 231, 32, 224, 202, 149, 13, 50, 27, 163, 203, 178, 0, 130, 202, 71, 62, 152,
            57, 183, 109, 8, 137, 142, 149, 182, 98, 59, 255, 254, 80,
        ],
    },
    PtxPin {
        source_sha256: [
            119, 197, 14, 91, 175, 248, 66, 227, 31, 13, 113, 98, 74, 87, 6, 244, 110, 215, 74, 86,
            205, 252, 94, 66, 17, 8, 109, 46, 240, 134, 113, 197,
        ],
        ptx_sha256: [
            26, 184, 184, 21, 110, 140, 130, 65, 49, 192, 12, 236, 218, 23, 127, 229, 125, 116, 178,
            134, 160, 43, 126, 90, 253, 250, 57, 172, 173, 170, 51, 230,
        ],
    },
    PtxPin {
        source_sha256: [
            198, 93, 153, 26, 217, 254, 112, 1, 1, 206, 1, 42, 128, 201, 79, 199, 222, 88, 33, 23,
            250, 227, 87, 197, 238, 168, 149, 67, 112, 25, 93, 143,
        ],
        ptx_sha256: [
            86, 35, 165, 174, 155, 46, 189, 47, 160, 16, 195, 52, 54, 127, 252, 84, 135, 154, 198,
            223, 118, 174, 240, 131, 129, 219, 211, 43, 15, 126, 243, 17,
        ],
    },
    PtxPin {
        source_sha256: [
            212, 254, 34, 27, 17, 86, 157, 183, 50, 71, 100, 75, 183, 145, 24, 179, 77, 4, 11, 73,
            193, 72, 151, 224, 186, 193, 88, 220, 212, 202, 53, 110,
        ],
        ptx_sha256: [
            25, 58, 221, 92, 180, 72, 245, 225, 147, 242, 15, 242, 72, 202, 68, 89, 171, 185, 98,
            180, 114, 102, 60, 0, 209, 137, 65, 49, 59, 250, 62, 188,
        ],
    },
];

/// Programs whose checked-in `.cu` was re-synced to the upstream Original after their PTX was sealed, and whose PTX
/// has not been rebuilt (the re-sync host has no nvcc). Their `PINS[..].source_sha256` is the digest of the
/// previous source, so [`admit`] refuses them. The server-side reseal (nvcc 13.2.86, group `experimental`,
/// `scripts/gpu-bringup/reseal_own.py --plan docs/cuda-seal-plan-additions-experimental.json`) refreshes both pin
/// fields and empties this list; the unit test `pending_reseal_lists_exactly_the_unsealed_sources` forces that.
pub const PENDING_RESEAL: &[Program] = &[
    Program::KvQ4,
    Program::KvQ8,
    Program::KvStream,
    Program::QsaAttn,
];

// ------------------------------------------------------------------------------------- entry signatures

/// One kernel parameter of a closed entry. A pointer is a device address; `PtrOpt` may be a 64-bit zero (the
/// `.cu` documents what null means for that entry). Scalars occupy one launch slot each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    Ptr,
    PtrOpt,
    I32,
    I64,
    F32,
}

#[derive(Debug)]
pub struct Entry {
    pub name: &'static CStr,
    /// Threads per block (the `.cu`'s `__launch_bounds__` is their product).
    pub block: [u32; 3],
    pub args: &'static [Arg],
}

use Arg::{F32 as F, I32 as I, I64 as L, Ptr as P, PtrOpt as N};

pub const MAX_ENTRY_ARGUMENTS: usize = 24;

pub const FWHT256: usize = 0;
pub const Q4_APPEND_STEP: usize = 1;
pub const Q4_APPEND_BATCH: usize = 2;
pub const Q4_GATHER_STEP: usize = 3;
pub static KV_Q4_ENTRIES: [Entry; 4] = [
    Entry {
        name: c"leleka_fwht256_f32",
        block: [32, 4, 1],
        args: &[P, P, L],
    },
    Entry {
        name: c"leleka_kv_append_q4_step",
        block: [32, 1, 1],
        args: &[P, P, P, P, P, P, I, I, I, N, N],
    },
    Entry {
        name: c"leleka_kv_append_q4_batch",
        block: [32, 1, 1],
        args: &[P, P, P, L, P, P, I, I, I, I, N, N, N, N],
    },
    Entry {
        name: c"leleka_kv_gather_q4_step",
        block: [32, 4, 1],
        args: &[P, P, P, P, P, I, I, I, P, P],
    },
];

pub const Q8_APPEND_STEP: usize = 0;
pub const Q8_GATHER_STEP: usize = 1;
pub static KV_Q8_ENTRIES: [Entry; 2] = [
    Entry {
        name: c"leleka_kv_append_q8_step",
        block: [64, 1, 1],
        args: &[N, P, N, P, P, P, N, P, I, I, I, N, N, N, N],
    },
    Entry {
        name: c"leleka_kv_gather_q8_step",
        block: [256, 1, 1],
        args: &[P, P, P, P, P, P, P, I, I, I, P, P],
    },
];

pub const STREAM_RESET: usize = 0;
pub const STREAM_RESOLVE: usize = 1;
pub const STREAM_COPY: usize = 2;
pub const RING_TABLE: usize = 3;
pub const COPY_U4: usize = 4;
pub static KV_STREAM_ENTRIES: [Entry; 5] = [
    Entry {
        name: c"leleka_kv_stream_reset",
        block: [256, 1, 1],
        args: &[P, P, P, P, P, L, L],
    },
    Entry {
        name: c"leleka_kv_stream_resolve",
        block: [1024, 1, 1],
        args: &[P, P, P, P, P, P, P, L, P, P, I, I, I],
    },
    Entry {
        name: c"leleka_kv_stream_copy",
        block: [128, 1, 1],
        args: &[P, P, P, P, N, N, N, P, N, N, N, I, I, I, I, I],
    },
    Entry {
        name: c"leleka_kv_ring_table",
        block: [256, 1, 1],
        args: &[P, L, L],
    },
    Entry {
        name: c"leleka_kv_copy_u4",
        block: [128, 1, 1],
        args: &[P, P, L],
    },
];

pub const KEYLESS_ROUTE: usize = 0;
pub static KEYLESS_ENTRIES: [Entry; 1] = [Entry {
    name: c"leleka_keyless_route_query",
    block: [256, 1, 1],
    args: &[P, P, I],
}];

pub const ATTN_CHUNK_M2: usize = 0;
pub const ATTN_CHUNK_M3: usize = 1;
pub const ATTN_CHUNK_M4: usize = 2;
pub const ATTN_MERGE: usize = 3;
pub static QSA_ATTN_ENTRIES: [Entry; 4] = [
    Entry {
        name: c"leleka_qsa_attn_chunk_m2",
        block: [256, 1, 1],
        args: &[P, P, P, P, P, P, I, I, P, P, P, I, I, L],
    },
    Entry {
        name: c"leleka_qsa_attn_chunk_m3",
        block: [256, 1, 1],
        args: &[P, P, P, P, P, P, P, I, I, P, P, P, I, I, L],
    },
    Entry {
        name: c"leleka_qsa_attn_chunk_m4",
        block: [256, 1, 1],
        args: &[P, P, P, P, P, P, N, I, P, P, I, I, P, P, P, I, I, L],
    },
    Entry {
        name: c"leleka_qsa_attn_merge",
        block: [256, 1, 1],
        args: &[P, P, P, I, P, L],
    },
];

pub const CVEC_APPLY: usize = 0;
pub static CVEC_ENTRIES: [Entry; 1] = [Entry {
    name: c"leleka_cvec_apply",
    block: [256, 1, 1],
    args: &[P, P, P, P, I, L, I, I, L, N, L, N, L, I],
}];

#[allow(dead_code)]
const _: Arg = F; // `F32` arguments exist in the ABI (the attention scale is a compile-time constant here)

// ------------------------------------------------------------------------------------------- geometry

pub type Grid = [u32; 3];

/// CUDA's launch limits: x up to 2^31 - 1, y and z up to 65535.
const MAX_GRID_X: u64 = (1 << 31) - 1;
const MAX_GRID_YZ: u64 = 65_535;

/// The three runtime integers of a paged KV cache (`QsaShapes` fields the KV kernels read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvShape {
    pub kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
}

pub const STREAM_RESET_GRID: Grid = [128, 1, 1];
pub const STREAM_RESOLVE_GRID: Grid = [1, 1, 1];
pub const STREAM_COPY_GRID: Grid = [96, 1, 1];
pub const RING_TABLE_GRID: Grid = [64, 1, 1];

/// Bytes of one query's step record (`kStepCount` ints).
pub const STEP_BYTES: u64 = 16;

// ------------------------------------------------------------------------------------ cached modules

/// The loaded entries of one program, cached per context like every other fixed kernel (the module is unloaded
/// by `Context::close`).
#[derive(Clone, Copy)]
pub(crate) struct LoadedProgram {
    pub module: crate::ffi::ModuleHandle,
    pub functions: [Option<crate::ffi::FunctionHandle>; 5],
}

#[cfg(test)]
mod tests;

mod impl_mode;
#[allow(unused_imports)]
pub(crate) use impl_mode::invalid;
#[allow(unused_imports)]
pub use impl_mode::admit_ptx;
#[allow(unused_imports)]
pub use impl_mode::source_is_sealed;
#[allow(unused_imports)]
pub use impl_mode::admit;
#[allow(unused_imports)]
use impl_mode::grid_x;
#[allow(unused_imports)]
use impl_mode::grid_yz;
mod impl_kvshape;
#[allow(unused_imports)]
pub use impl_kvshape::fwht_grid;
#[allow(unused_imports)]
pub use impl_kvshape::fwht_bytes;
#[allow(unused_imports)]
pub use impl_kvshape::q4_step_grid;
#[allow(unused_imports)]
pub use impl_kvshape::q4_batch_grid;
#[allow(unused_imports)]
pub use impl_kvshape::q4_gather_grid;
#[allow(unused_imports)]
pub use impl_kvshape::q8_step_grid;
#[allow(unused_imports)]
pub use impl_kvshape::q8_gather_grid;
#[allow(unused_imports)]
pub use impl_kvshape::copy_u4_grid;
#[allow(unused_imports)]
pub use impl_kvshape::check_stream_resolve;
#[allow(unused_imports)]
use impl_kvshape::stream_error_text;
#[allow(unused_imports)]
pub use impl_kvshape::keyless_grid;
#[allow(unused_imports)]
pub use impl_kvshape::keyless_matrices_bytes;
#[allow(unused_imports)]
pub use impl_kvshape::cvec_grid;
#[allow(unused_imports)]
pub use impl_kvshape::attn_chunk_grid;
#[allow(unused_imports)]
pub use impl_kvshape::attn_merge_grid;
#[allow(unused_imports)]
pub use impl_kvshape::attn_scratch_floats;
