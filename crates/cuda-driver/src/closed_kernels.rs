//! Pure, platform-independent half of the closed driver programs for three Original kernel families that had a pure
//! model and a CUDA source but no GPU owner: the short-context FlashAttention (`native_flash_attn.cu`, a (32, 4)
//! block), the legacy S-form GEMVs (`s_gemv.cu`, `s2_gemv*.cu`, dynamic shared memory) and the arena poison fill
//! (`device.cu`). The Linux-gated driver half is `closed_kernels_gpu`.
//!
//! Like the experimental programs, a program refuses to open while its PTX pin is zero or does not match the bytes ([`ExperimentalError::Unpinned`]);
//! nothing in the engine selects any of these by default. Entry names, argument layouts and launch geometry are fixed
//! tables here, cross-checked against the checked-in `.cu` text by the unit tests; the planners and admission rules
//! they call are the already tested pure modules (`native_flash_attn`, `s_gemv_legacy`, `device_arena`).
//!
//! STATUS: the three PTX assets were compiled with nvcc 13.2.86 and sealed on 2026-10-15 (the pins match the
//! checked-in bytes). Loading on a GPU is verified separately by the host smokes (`closed_kernels_gpu_smoke.rs`,
//! `#[ignore]`d); no numerical claim is made here.

use crate::{
    experimental::{Arg, ExperimentalError, MAX_ENTRY_ARGUMENTS, PtxPin, Result, invalid},
    native_flash_attn as flash, qwen_ffi,
    s_gemv_legacy::{Kernel, Plan, SForm},
};
use std::ffi::CStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Program {
    /// `native_flash_attn.cu`: `attend<<<24, dim3(32, 4)>>>`.
    NativeFlashAttn = 0,
    /// `s_gemv.cu`, `s2_gemv.cu`, `s2_gemv_quads.cu`, `s2_gemv_q8.cu`, `s2_gemv_fast.cu`: seventeen entries.
    SGemvLegacy = 1,
    /// `device.cu`'s `poison_kernel`.
    DevicePoison = 2,
}

macro_rules! ptx_asset {
    ($name:ident, $file:literal) => {
        /// Frozen-asset bytes plus the single ABI NUL, like every other fixed asset.
        pub static $name: &[u8] = concat!(include_str!($file), "\0").as_bytes();
    };
}
ptx_asset!(NATIVE_FLASH_ATTN_PTX, "native_flash_attn.ptx");
ptx_asset!(S_GEMV_LEGACY_PTX, "s_gemv_legacy.ptx");
ptx_asset!(DEVICE_POISON_PTX, "device_poison.ptx");

/// TODO-ROOT: freeze each after `nvcc` builds the matching `.cu` and the `#[ignore]d` GPU smoke passes.
pub const PINS: [PtxPin; 3] = [
    PtxPin {
        source_sha256: [
            92, 183, 59, 88, 146, 201, 66, 56, 174, 58, 68, 112, 170, 113, 88, 85, 80, 193, 82, 105,
            131, 234, 11, 86, 85, 40, 31, 41, 79, 53, 71, 52,
        ],
        ptx_sha256: [
            190, 53, 62, 97, 154, 21, 165, 102, 229, 123, 174, 18, 160, 191, 48, 204, 23, 18, 162,
            129, 188, 230, 146, 143, 59, 183, 108, 20, 229, 17, 75, 186,
        ],
    },
    PtxPin {
        source_sha256: [
            9, 34, 187, 150, 202, 59, 47, 17, 16, 80, 154, 218, 178, 66, 207, 118, 250, 31, 145, 12,
            222, 133, 157, 30, 78, 65, 80, 198, 7, 181, 25, 82,
        ],
        ptx_sha256: [
            58, 180, 209, 42, 94, 151, 196, 226, 244, 96, 44, 108, 135, 35, 114, 197, 192, 104, 93,
            140, 241, 162, 2, 96, 175, 110, 15, 82, 5, 172, 118, 213,
        ],
    },
    PtxPin {
        source_sha256: [
            107, 44, 169, 146, 172, 57, 213, 182, 177, 130, 10, 116, 74, 216, 188, 160, 63, 100, 38,
            48, 43, 193, 120, 192, 211, 8, 158, 79, 118, 123, 97, 14,
        ],
        ptx_sha256: [
            88, 123, 9, 122, 32, 26, 103, 48, 232, 254, 85, 67, 41, 25, 135, 187, 248, 7, 218, 114,
            218, 18, 184, 224, 161, 105, 249, 229, 232, 246, 166, 88,
        ],
    },
];

// ------------------------------------------------------------------------------------- entry signatures

#[derive(Debug)]
pub struct Entry {
    pub name: &'static CStr,
    pub args: &'static [Arg],
}

use Arg::{F32 as F, I32 as I, I64 as L, Ptr as P, PtrOpt as N};

pub static FLASH_ENTRIES: [Entry; 1] = [Entry {
    name: c"leleka_native_flash_attn_short",
    // q, k, v, step, max_context, padded_length, scale, out, status, mask
    args: &[P, P, P, P, I, I, F, P, P, N],
}];
pub const FLASH_SHORT: usize = 0;

/// `(x, codes, scales, offset, y, n_in, n_out, bias, codebook, group_elems, has_offset)`
const S_FP16: &[Arg] = &[P, P, P, N, P, L, L, I, I, I, I];
/// `(..., group_elems, group_shift, has_offset, threads_per_row)`
const S_SPLIT: &[Arg] = &[P, P, P, N, P, L, L, I, I, I, I, I, I];
/// `(x, codes, scales, offset, y, n_in, n_out, bias, codebook, group_shift, has_offset)`
const S_Q8: &[Arg] = &[P, P, P, N, P, L, L, I, I, I, I];
/// `(x, codes, scales, y, n_in, n_out)`
const S2_PLAIN: &[Arg] = &[P, P, P, P, L, L];
/// `(x, codes, scales, y, n_in, n_out, threads_per_row)`
const S2_TPR: &[Arg] = &[P, P, P, P, L, L, I];

/// Order is `Kernel::ALL_ENTRIES`.
pub static S_GEMV_ENTRIES: [Entry; 17] = [
    Entry {
        name: c"leleka_s_gemv_2",
        args: S_FP16,
    },
    Entry {
        name: c"leleka_s_gemv_4",
        args: S_FP16,
    },
    Entry {
        name: c"leleka_s_gemv_8",
        args: S_FP16,
    },
    Entry {
        name: c"leleka_s_gemv_split_2",
        args: S_SPLIT,
    },
    Entry {
        name: c"leleka_s_gemv_split_4",
        args: S_SPLIT,
    },
    Entry {
        name: c"leleka_s_gemv_split_8",
        args: S_SPLIT,
    },
    Entry {
        name: c"leleka_s_gemv_q8k_4",
        args: S_FP16,
    },
    Entry {
        name: c"leleka_s_gemv_q8k_8",
        args: S_FP16,
    },
    Entry {
        name: c"leleka_s_gemv_q8k_split_4",
        args: S_Q8,
    },
    Entry {
        name: c"leleka_s_gemv_q8k_split_8",
        args: S_Q8,
    },
    Entry {
        name: c"leleka_s_gemv_q8_0_split_4",
        args: S_Q8,
    },
    Entry {
        name: c"leleka_s_gemv_q8_0_split_8",
        args: S_Q8,
    },
    Entry {
        name: c"leleka_s2_gemv",
        args: S2_PLAIN,
    },
    Entry {
        name: c"leleka_s2_gemv_quads",
        args: S2_TPR,
    },
    Entry {
        name: c"leleka_s2_gemv_q8",
        args: S2_TPR,
    },
    Entry {
        name: c"leleka_s2_gemv_fast_staged",
        args: S2_TPR,
    },
    Entry {
        name: c"leleka_s2_gemv_fast_unstaged",
        args: S2_TPR,
    },
];

pub const POISON_F32: usize = 0;
pub static POISON_ENTRIES: [Entry; 1] = [Entry {
    name: c"leleka_poison_f32",
    // p, n_floats (uint64_t)
    args: &[P, L],
}];

// --------------------------------------------------------------------------------------- argument slots

/// Which operand a pointer slot takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Q,
    K,
    V,
    Step,
    Out,
    Status,
    Mask,
    X,
    Codes,
    Scales,
    Offset,
    Y,
    Poison,
}

/// One kernel parameter: an operand, a null pointer, or a typed scalar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Slot {
    Ptr(Role),
    Null,
    I32(i32),
    I64(i64),
    F32(f32),
}

/// Bytes each buffer of a short FlashAttention launch must hold.
pub struct FlashBytes {
    pub q: u64,
    pub kv: u64,
    pub step: u64,
    pub out: u64,
    pub status: u64,
    pub mask: u64,
}

/// The operand byte counts of an S-form GEMV launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SBytes {
    pub x: u64,
    pub codes: u64,
    pub scales: u64,
    pub offset: Option<u64>,
    pub y: u64,
}

#[cfg(test)]
mod tests;

mod impl_program;
#[allow(unused_imports)]
pub use impl_program::admit_ptx;
#[allow(unused_imports)]
pub use impl_program::admit;
#[allow(unused_imports)]
pub use impl_program::s_gemv_entry_index;
#[allow(unused_imports)]
pub use impl_program::conforms;
#[allow(unused_imports)]
pub use impl_program::flash_slots;
#[allow(unused_imports)]
pub use impl_program::flash_bytes;
#[allow(unused_imports)]
pub use impl_program::poison_slots;
#[allow(unused_imports)]
use impl_program::s_activation_bytes;
#[allow(unused_imports)]
pub use impl_program::s_operand_bytes;
mod s_gemv_slots_fn;
#[allow(unused_imports)]
pub use s_gemv_slots_fn::s_gemv_slots;
