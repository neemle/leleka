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

impl Program {
    pub const ALL: [Program; 3] = [
        Program::NativeFlashAttn,
        Program::SGemvLegacy,
        Program::DevicePoison,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::NativeFlashAttn => "native_flash_attn",
            Self::SGemvLegacy => "s_gemv_legacy",
            Self::DevicePoison => "device_poison",
        }
    }
    pub fn ptx(self) -> &'static [u8] {
        match self {
            Self::NativeFlashAttn => NATIVE_FLASH_ATTN_PTX,
            Self::SGemvLegacy => S_GEMV_LEGACY_PTX,
            Self::DevicePoison => DEVICE_POISON_PTX,
        }
    }
    pub const fn pin(self) -> &'static PtxPin {
        &PINS[self as usize]
    }
    /// The checked-in CUDA C++ source (a literal port of the named Original files).
    pub const fn source(self) -> &'static str {
        match self {
            Self::NativeFlashAttn => include_str!("native_flash_attn.cu"),
            Self::SGemvLegacy => include_str!("s_gemv_legacy.cu"),
            Self::DevicePoison => include_str!("device_poison.cu"),
        }
    }
    pub fn entries(self) -> &'static [Entry] {
        match self {
            Self::NativeFlashAttn => &FLASH_ENTRIES,
            Self::SGemvLegacy => &S_GEMV_ENTRIES,
            Self::DevicePoison => &POISON_ENTRIES,
        }
    }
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

/// Fail closed: zero pins, malformed bytes or a digest mismatch all refuse.
pub fn admit_ptx(program: Program, ptx: &'static [u8], pin: &PtxPin) -> Result<()> {
    let refuse = ExperimentalError::Unpinned(program.name());
    if pin.source_sha256 == [0; 32] || pin.ptx_sha256 == [0; 32] {
        return Err(refuse);
    }
    if ptx.len() < 2
        || ptx.last() != Some(&0)
        || ptx[..ptx.len() - 1].contains(&0)
        || !ptx.is_ascii()
    {
        return Err(refuse);
    }
    if qwen_ffi::sha256(&ptx[..ptx.len() - 1]) != pin.ptx_sha256 {
        return Err(refuse);
    }
    Ok(())
}

/// The gate: no driver call happens before it passes.
pub fn admit(program: Program) -> Result<()> {
    admit_ptx(program, program.ptx(), program.pin())
}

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

/// Index of a planned kernel's entry in [`S_GEMV_ENTRIES`].
pub fn s_gemv_entry_index(kernel: Kernel) -> usize {
    Kernel::ALL_ENTRIES
        .iter()
        .position(|name| *name == kernel.entry())
        .expect("every planned kernel is an exported entry")
}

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

impl Slot {
    pub fn kind(self) -> Arg {
        match self {
            Self::Ptr(_) => Arg::Ptr,
            Self::Null => Arg::PtrOpt,
            Self::I32(_) => Arg::I32,
            Self::I64(_) => Arg::I64,
            Self::F32(_) => Arg::F32,
        }
    }
}

/// The slots agree with the entry's fixed signature (an optional pointer may be given or null).
pub fn conforms(entry: &Entry, slots: &[Slot]) -> bool {
    slots.len() <= MAX_ENTRY_ARGUMENTS
        && entry.args.len() == slots.len()
        && entry
            .args
            .iter()
            .zip(slots)
            .all(|(want, slot)| match (want, slot.kind()) {
                (Arg::PtrOpt, Arg::Ptr | Arg::PtrOpt) => true,
                (a, b) => *a == b,
            })
}

/// `leleka_native_flash_attn_short(q, k, v, step, max_context, padded_length, scale, out, status, mask)`.
pub fn flash_slots(max_context: i32, with_mask: bool) -> Vec<Slot> {
    vec![
        Slot::Ptr(Role::Q),
        Slot::Ptr(Role::K),
        Slot::Ptr(Role::V),
        Slot::Ptr(Role::Step),
        Slot::I32(max_context),
        Slot::I32(flash::PADDED_LENGTH),
        Slot::F32(flash::SCALE),
        Slot::Ptr(Role::Out),
        Slot::Ptr(Role::Status),
        if with_mask {
            Slot::Ptr(Role::Mask)
        } else {
            Slot::Null
        },
    ]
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
pub fn flash_bytes(capacity: i64) -> Result<FlashBytes> {
    if capacity < flash::MIN_CAPACITY || capacity as u64 > (usize::MAX / 1024) as u64 {
        return invalid("native FlashAttention needs capacity >= 256 cells");
    }
    Ok(FlashBytes {
        q: (flash::HEADS * flash::HEAD_DIM * 4) as u64,
        kv: capacity as u64 * 1024,
        step: (flash::STEP_COUNT * 4) as u64,
        out: (flash::HEADS * flash::HEAD_DIM * 4) as u64,
        status: 4,
        mask: (flash::MAX_CONTEXT as u64) * 2,
    })
}

/// `leleka_poison_f32(p, n_floats)` for one slice of the constructor's loop.
pub fn poison_slots(n_floats: u64) -> Result<Vec<Slot>> {
    Ok(vec![
        Slot::Ptr(Role::Poison),
        Slot::I64(i64::try_from(n_floats).or_else(|_| invalid("poison slice exceeds i64"))?),
    ])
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

fn s_activation_bytes(kernel: Kernel, n_in: u64) -> u64 {
    use crate::s_gemv_legacy::{
        Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, Q8K_BLOCK_BYTES, Q8K_BLOCK_ELEMS,
    };
    match kernel {
        Kernel::SGemvQ8k(_) | Kernel::SGemvQ8kSplit(_) => {
            n_in / Q8K_BLOCK_ELEMS as u64 * Q8K_BLOCK_BYTES as u64
        }
        Kernel::SGemvQ80Split(_) | Kernel::S2GemvQ8 => {
            n_in / Q8_0_BLOCK_ELEMS as u64 * Q8_0_BLOCK_BYTES as u64
        }
        _ => n_in * 2,
    }
}

/// Bytes the operands must hold: fp16 / `block_q8_K` / `block_q8_0` activation, `n_in / (8 / bits)` code bytes and
/// `n_in / group` scales (and offsets) per row, `n_out` floats out. The S2 kernels are the 2-bit, group-64 form
/// without offsets.
pub fn s_operand_bytes(kernel: Kernel, form: &SForm, n_in: i64, n_out: i64) -> Result<SBytes> {
    if n_in <= 0 || n_out <= 0 {
        return invalid("S-form GEMV needs positive n_in and n_out");
    }
    let (n_in, n_out) = (n_in as u64, n_out as u64);
    let s2 = matches!(
        kernel,
        Kernel::S2Gemv
            | Kernel::S2GemvQuads
            | Kernel::S2GemvQ8
            | Kernel::S2GemvFastStaged
            | Kernel::S2GemvFastUnstaged
    );
    let (bits, group, offset) = if s2 {
        (2u64, crate::s_gemv_legacy::S2_QK as u64, false)
    } else {
        (
            form.code_bits as u64,
            form.group_elems as u64,
            form.has_offset,
        )
    };
    if bits == 0 || group == 0 || n_in % group != 0 || n_in * bits % 8 != 0 {
        return invalid("S-form GEMV rows must hold whole groups and whole code bytes");
    }
    let scales = n_out * (n_in / group) * 4;
    Ok(SBytes {
        x: s_activation_bytes(kernel, n_in),
        codes: n_out * (n_in * bits / 8),
        scales,
        offset: offset.then_some(scales),
        y: n_out * 4,
    })
}

/// The kernel arguments of a planned S-form GEMV, in the entry's order. `offset_present` is `offset != nullptr`.
pub fn s_gemv_slots(
    plan: &Plan,
    form: &SForm,
    n_in: i64,
    n_out: i64,
    offset_present: bool,
) -> Vec<Slot> {
    let offset = if offset_present {
        Slot::Ptr(Role::Offset)
    } else {
        Slot::Null
    };
    let tpr = Slot::I32(plan.launch.block[0] as i32);
    let head = |with_offset: bool| -> Vec<Slot> {
        let mut v = vec![
            Slot::Ptr(Role::X),
            Slot::Ptr(Role::Codes),
            Slot::Ptr(Role::Scales),
        ];
        if with_offset {
            v.push(offset);
        }
        v.push(Slot::Ptr(Role::Y));
        v.extend([Slot::I64(n_in), Slot::I64(n_out)]);
        v
    };
    let (bias, codebook, has_offset) = (
        Slot::I32(form.code_bias),
        Slot::I32(form.codebook as i32),
        Slot::I32(i32::from(form.has_offset)),
    );
    match plan.kernel {
        Kernel::SGemv(_) | Kernel::SGemvQ8k(_) => {
            let mut v = head(true);
            v.extend([bias, codebook, Slot::I32(form.group_elems), has_offset]);
            v
        }
        Kernel::SGemvSplit(_) => {
            let mut v = head(true);
            v.extend([
                bias,
                codebook,
                Slot::I32(form.group_elems),
                Slot::I32(plan.group_shift),
                has_offset,
                tpr,
            ]);
            v
        }
        Kernel::SGemvQ8kSplit(_) | Kernel::SGemvQ80Split(_) => {
            let mut v = head(true);
            v.extend([bias, codebook, Slot::I32(plan.group_shift), has_offset]);
            v
        }
        Kernel::S2Gemv => head(false),
        Kernel::S2GemvQuads
        | Kernel::S2GemvQ8
        | Kernel::S2GemvFastStaged
        | Kernel::S2GemvFastUnstaged => {
            let mut v = head(false);
            v.push(tpr);
            v
        }
    }
}

#[cfg(test)]
mod tests;
