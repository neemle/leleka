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

impl Mode {
    pub const ALL: [Mode; 6] = [
        Mode::KvQ40,
        Mode::KvK8V4,
        Mode::KvRotatedInt8,
        Mode::KeylessVOnly,
        Mode::KvStreamed,
        Mode::ControlVectors,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::KvQ40 => "kv-q4_0",
            Self::KvK8V4 => "kv-k8v4",
            Self::KvRotatedInt8 => "kv-int8-rotated",
            Self::KeylessVOnly => "keyless-v-only",
            Self::KvStreamed => "kv-streamed",
            Self::ControlVectors => "control-vectors",
        }
    }
    const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// The set of explicitly enabled experimental modes. `Default` is all-off; nothing in the engine turns a mode
/// on except an operator's explicit request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OptIn {
    bits: u8,
}

impl OptIn {
    pub const NONE: OptIn = OptIn { bits: 0 };
    pub fn with(mut self, mode: Mode) -> Self {
        self.bits |= mode.bit();
        self
    }
    pub fn is_enabled(&self, mode: Mode) -> bool {
        self.bits & mode.bit() != 0
    }
    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }
    pub fn modes(&self) -> impl Iterator<Item = Mode> + '_ {
        Mode::ALL.into_iter().filter(|m| self.is_enabled(*m))
    }
    /// Whether any mode that needs `program` is enabled.
    pub fn enables(&self, program: Program) -> bool {
        program.needed_by().iter().any(|m| self.is_enabled(*m))
    }
    /// Stable text for a configuration digest: empty when nothing is enabled, otherwise the sorted mode names.
    pub fn digest_text(&self) -> String {
        self.modes().map(Mode::name).collect::<Vec<_>>().join(",")
    }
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

impl Program {
    pub const ALL: [Program; 6] = [
        Program::KvQ4,
        Program::KvQ8,
        Program::KvStream,
        Program::Keyless,
        Program::QsaAttn,
        Program::Cvec,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::KvQ4 => "kv_q4",
            Self::KvQ8 => "kv_q8",
            Self::KvStream => "kv_stream",
            Self::Keyless => "keyless",
            Self::QsaAttn => "qsa_attn",
            Self::Cvec => "cvec",
        }
    }
    /// The modes any one of which makes the program reachable.
    pub const fn needed_by(self) -> &'static [Mode] {
        match self {
            Self::KvQ4 => &[Mode::KvQ40, Mode::KvK8V4, Mode::KvRotatedInt8],
            Self::KvQ8 => &[Mode::KvK8V4, Mode::KvRotatedInt8, Mode::KeylessVOnly],
            Self::KvStream => &[Mode::KvStreamed],
            Self::Keyless => &[Mode::KeylessVOnly],
            Self::QsaAttn => &[Mode::KvQ40, Mode::KvK8V4, Mode::KeylessVOnly],
            Self::Cvec => &[Mode::ControlVectors],
        }
    }
    pub fn ptx(self) -> &'static [u8] {
        match self {
            Self::KvQ4 => KV_Q4_PTX,
            Self::KvQ8 => KV_Q8_PTX,
            Self::KvStream => KV_STREAM_PTX,
            Self::Keyless => KEYLESS_PTX,
            Self::QsaAttn => QSA_ATTN_PTX,
            Self::Cvec => CVEC_PTX,
        }
    }
    pub const fn pin(self) -> &'static PtxPin {
        &PINS[self as usize]
    }
    /// The checked-in CUDA C++ source of the program (a literal port of the named Original file).
    pub const fn source(self) -> &'static str {
        match self {
            Self::KvQ4 => include_str!("experimental_kv_q4.cu"),
            Self::KvQ8 => include_str!("experimental_kv_q8.cu"),
            Self::KvStream => include_str!("experimental_kv_stream.cu"),
            Self::Keyless => include_str!("experimental_keyless.cu"),
            Self::QsaAttn => include_str!("experimental_qsa_attn.cu"),
            Self::Cvec => include_str!("experimental_cvec.cu"),
        }
    }
    pub fn entries(self) -> &'static [Entry] {
        match self {
            Self::KvQ4 => &KV_Q4_ENTRIES,
            Self::KvQ8 => &KV_Q8_ENTRIES,
            Self::KvStream => &KV_STREAM_ENTRIES,
            Self::Keyless => &KEYLESS_ENTRIES,
            Self::QsaAttn => &QSA_ATTN_ENTRIES,
            Self::Cvec => &CVEC_ENTRIES,
        }
    }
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
impl fmt::Display for ExperimentalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::NotEnabled(program) => write!(
                f,
                "experimental program {program} is off: enable one of its modes explicitly"
            ),
            Self::Unpinned(program) => write!(
                f,
                "experimental program {program} PTX is not pinned for its checked-in source (TODO-ROOT: pin zero, PTX bytes or source digest differ)"
            ),
            Self::Driver(error) => write!(f, "{error}"),
        }
    }
}
impl std::error::Error for ExperimentalError {}
impl From<Error> for ExperimentalError {
    fn from(error: Error) -> Self {
        Self::Driver(error)
    }
}
pub type Result<T> = std::result::Result<T, ExperimentalError>;
pub(crate) fn invalid<T>(message: &'static str) -> Result<T> {
    Err(ExperimentalError::Invalid(message))
}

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

/// Whether the PTX pinned for `program` was built from the checked-in `.cu` (the pin's `source_sha256` is the
/// digest of that source).
pub fn source_is_sealed(program: Program) -> bool {
    qwen_ffi::sha256(program.source().as_bytes()) == program.pin().source_sha256
}

/// All gates in order: opt-in, the PTX pin, then the source seal. No driver call happens before all pass.
pub fn admit(program: Program, opt_in: &OptIn) -> Result<()> {
    if !opt_in.enables(program) {
        return Err(ExperimentalError::NotEnabled(program.name()));
    }
    admit_ptx(program, program.ptx(), program.pin())?;
    if !source_is_sealed(program) {
        return Err(ExperimentalError::Unpinned(program.name()));
    }
    Ok(())
}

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

fn grid_x(blocks: u64) -> Result<u32> {
    if blocks == 0 || blocks > MAX_GRID_X {
        return invalid("experimental launch grid exceeds the CUDA x limit (or is empty)");
    }
    Ok(blocks as u32)
}
fn grid_yz(value: u64) -> Result<u32> {
    if value == 0 || value > MAX_GRID_YZ {
        return invalid("experimental launch grid exceeds the CUDA y/z limit (or is empty)");
    }
    Ok(value as u32)
}

/// The three runtime integers of a paged KV cache (`QsaShapes` fields the KV kernels read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvShape {
    pub kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
}

impl KvShape {
    pub const fn real() -> Self {
        Self {
            kv_heads: 2,
            head_dim: 256,
            page_size: 4,
        }
    }
    pub fn as_qsa(&self) -> QsaShapes {
        let mut s = QsaShapes::real();
        s.n_head_kv = i64::from(self.kv_heads);
        s.n_head = 12 * i64::from(self.kv_heads);
        s.head_dim = i64::from(self.head_dim);
        s.page_size = i64::from(self.page_size);
        s
    }
    fn base(&self) -> Result<()> {
        if self.kv_heads == 0 || self.page_size == 0 || self.head_dim == 0 {
            return invalid("KV shape needs positive heads, head_dim and page_size");
        }
        if u64::from(self.kv_heads) > MAX_GRID_YZ || self.page_size > 1 << 20 || self.kv_heads > 64
        {
            return invalid("KV shape is beyond the closed programs' limits");
        }
        Ok(())
    }
    /// Q4_0 and the FWHT are 256-wide (`need_256`).
    pub fn check_q4(&self) -> Result<()> {
        self.base()?;
        if self.head_dim != 256 {
            return invalid("head_dim must be 256 (the Hadamard transform's size)");
        }
        Ok(())
    }
    /// INT8: whole 64-value groups (`validate`).
    pub fn check_q8(&self) -> Result<()> {
        self.base()?;
        if !self.head_dim.is_multiple_of(kv_q8::KV_Q8_GROUP as u32) {
            return invalid("head_dim must be a multiple of 64");
        }
        Ok(())
    }
    /// The attention kernels: `head_dim == 256`, `n_head == 12 * n_kv_heads` (derived here).
    pub fn check_attn(&self) -> Result<()> {
        self.check_q4()
    }
    pub fn n_head(&self) -> u32 {
        12 * self.kv_heads
    }
    /// Rows of the pool arrays for `pages` pages.
    pub fn rows(&self, pages: u64) -> u64 {
        pages * u64::from(self.kv_heads) * u64::from(self.page_size)
    }
    pub fn q4_bytes(&self, pages: u64) -> u64 {
        self.rows(pages) * q4_0::bytes_per_head(self.head_dim as usize)
    }
    pub fn q8_code_bytes(&self, pages: u64) -> u64 {
        self.rows(pages) * u64::from(self.head_dim)
    }
    pub fn q8_scale_bytes(&self, pages: u64) -> u64 {
        self.rows(pages) * u64::from(self.head_dim / kv_q8::KV_Q8_GROUP as u32) * 2
    }
    /// fp16 scratch of a gather: `[id][kv_head][head_dim]`.
    pub fn gather_scratch_bytes(&self, max_ids: u64) -> u64 {
        max_ids * u64::from(self.kv_heads) * u64::from(self.head_dim) * 2
    }
}

/// `fwht256_cuda`: `rows` rows of 256 floats, 4 rows per block.
pub fn fwht_grid(rows: u64) -> Result<Grid> {
    Ok([grid_x(rows.div_ceil(4))?, 1, 1])
}
pub fn fwht_bytes(rows: u64) -> u64 {
    rows * 256 * 4
}
pub fn q4_step_grid(shape: &KvShape) -> Result<Grid> {
    shape.check_q4()?;
    Ok([shape.kv_heads, shape.head_dim / q4_0::QK4_0 as u32, 2])
}
pub fn q4_batch_grid(tokens: u64, shape: &KvShape) -> Result<Grid> {
    shape.check_q4()?;
    Ok([
        grid_x(tokens)?,
        shape.kv_heads,
        shape.head_dim / q4_0::QK4_0 as u32,
    ])
}
pub fn q4_gather_grid(max_ids: u64, shape: &KvShape) -> Result<Grid> {
    shape.check_q4()?;
    let blocks =
        max_ids * u64::from(shape.kv_heads) * u64::from(shape.head_dim / q4_0::QK4_0 as u32);
    Ok([grid_x(blocks.div_ceil(4))?, 1, 1])
}
pub fn q8_step_grid(shape: &KvShape, with_keys: bool) -> Result<Grid> {
    shape.check_q8()?;
    Ok([
        shape.kv_heads,
        shape.head_dim / kv_q8::KV_Q8_GROUP as u32,
        if with_keys { 2 } else { 1 },
    ])
}
pub fn q8_gather_grid(max_ids: u64, shape: &KvShape) -> Result<Grid> {
    shape.check_q8()?;
    let total = max_ids * u64::from(shape.kv_heads) * u64::from(shape.head_dim / 4);
    Ok([grid_x(total.div_ceil(256))?, 1, 1])
}

pub const STREAM_RESET_GRID: Grid = [128, 1, 1];
pub const STREAM_RESOLVE_GRID: Grid = [1, 1, 1];
pub const STREAM_COPY_GRID: Grid = [96, 1, 1];
pub const RING_TABLE_GRID: Grid = [64, 1, 1];
/// `ceil(n_u4 / 128)` blocks of a grid-stride copy, capped at 4096.
pub fn copy_u4_grid(n_u4: u64) -> Result<Grid> {
    Ok([grid_x(n_u4.div_ceil(128).min(4096))?, 1, 1])
}

/// `kv_stream_resolve`'s host guards (the slot sweep needs at least one resolve block of slots, a block's
/// scale run must be 16-byte aligned, one call's distinct blocks must fit).
pub fn check_stream_resolve(shape: &KvShape, n_slots: u64, n_q: u64, cap: u64) -> Result<()> {
    shape.check_q8()?;
    if n_q == 0 || n_q > MAX_GRID_YZ || cap == 0 || cap > i32::MAX as u64 {
        return invalid("streaming resolve needs 1..=65535 queries and a positive cap");
    }
    if n_slots > i32::MAX as u64 {
        return invalid("streaming resolve has too many slots");
    }
    leleka_experimental_ref::kv_stream::check_resolve(
        &shape.as_qsa(),
        n_slots as i64,
        n_q as i64,
        cap as i64,
    )
    .map_err(|e| ExperimentalError::Invalid(stream_error_text(e)))
}
fn stream_error_text(e: leleka_experimental_ref::kv_stream::StreamError) -> &'static str {
    use leleka_experimental_ref::kv_stream::StreamError as E;
    match e {
        E::TooFewSlots => {
            "kv_stream: fewer slots than the resolve block (1024): the clock sweep would take a slot twice"
        }
        E::CallTooLarge => "kv_stream: slots cannot hold the distinct blocks of one call",
        E::ScaleRunAlignment => "kv_stream: a block's scale run must be a multiple of 16 bytes",
        E::BadMissOrder => "kv_stream: bad miss order",
        E::BlockOutOfRange => "kv_stream: block out of range",
        E::NotStreamable => "kv_stream: the format cannot stream",
    }
}

/// `keyless_route_query`: one block per (token, head).
pub fn keyless_grid(tokens: u64, heads: u64) -> Result<Grid> {
    keyless::check_route_geometry(tokens as i64, heads as i64, keyless::DIM as i64)
        .map_err(|_| ExperimentalError::Invalid("keyless routing geometry is invalid"))?;
    Ok([grid_x(tokens * heads)?, 1, 1])
}
pub const fn keyless_matrices_bytes(heads: u64) -> u64 {
    heads * 256 * 256 * 4
}

/// `cvec_apply`: one block per (hyper-connection stream, token).
pub fn cvec_grid(hc: u64, tokens: u64, n_embd: u64) -> Result<Grid> {
    if n_embd == 0 || n_embd > (cvec::THREADS * cvec::MAXK) as u64 {
        return invalid("control vector: unsupported n_embd");
    }
    Ok([grid_yz(hc)?, grid_yz(tokens)?, 1])
}

/// `qsa_decode_attn_batch`'s chunk launch: `(n_chunks, n_kv_heads, n_q)`.
pub fn attn_chunk_grid(cap: u64, shape: &KvShape, n_q: u64) -> Result<Grid> {
    shape.check_attn()?;
    if cap == 0 || cap > i32::MAX as u64 || n_q == 0 || n_q > MAX_GRID_YZ {
        return invalid("attention needs a positive cap and 1..=65535 queries");
    }
    Ok([
        grid_x(cap.div_ceil(leleka_experimental_ref::attn::CHUNK as u64))?,
        shape.kv_heads,
        n_q as u32,
    ])
}
pub fn attn_merge_grid(shape: &KvShape, n_q: u64) -> Result<Grid> {
    shape.check_attn()?;
    Ok([shape.n_head(), grid_yz(n_q)?, 1])
}
/// `qsa_decode_attn_scratch_floats(cap)`: the per-query stride of the three partial buffers.
pub fn attn_scratch_floats(cap: u64, shape: &KvShape) -> u64 {
    leleka_experimental_ref::attn::scratch_floats(cap as i64, &shape.as_qsa())
}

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

impl Context<'_> {
    /// Unload every cached experimental module, taking each slot before the single attempt. A poisoned context
    /// only retains the driver.
    pub(crate) fn unload_experimental(&self) -> crate::Result<()> {
        let mut result = Ok(());
        for slot in &self.experimental {
            let Some(program) = slot.take() else { continue };
            if self.poisoned.get() {
                std::mem::forget(std::rc::Rc::clone(&self.driver.api));
                continue;
            }
            let guard = match self.enter() {
                Ok(guard) => guard,
                Err(error) => {
                    self.poisoned.set(true);
                    result = crate::combine(result, Err(error));
                    continue;
                }
            };
            let unload = self.driver.api.unload(program.module);
            if unload.is_err() {
                self.poisoned.set(true);
                std::mem::forget(std::rc::Rc::clone(&self.driver.api));
            }
            result = crate::combine(result, crate::combine(unload, guard.finish()));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_params(source: &str, name: &str) -> (Vec<&'static str>, u32) {
        let at = source
            .find(&format!(" {name}("))
            .unwrap_or_else(|| panic!("{name} not in source"));
        let head = &source[..at];
        let decl = head
            .rfind("extern \"C\" __global__")
            .expect("extern C entry");
        let bounds = head[decl..]
            .split("__launch_bounds__(")
            .nth(1)
            .expect("launch bounds");
        let threads: u32 = bounds.split(')').next().unwrap().trim().parse().unwrap();
        let rest = &source[at + name.len() + 2..];
        let close = rest.find(") {").expect("parameter list end");
        let kinds = rest[..close]
            .split(',')
            .map(|param| {
                let p = param.trim();
                if p.contains('*') {
                    "ptr"
                } else if p.starts_with("long long") {
                    "i64"
                } else if p.starts_with("int ") {
                    "i32"
                } else if p.starts_with("float ") {
                    "f32"
                } else {
                    panic!("unrecognised parameter `{p}` of {name}")
                }
            })
            .collect();
        (kinds, threads)
    }

    #[test]
    fn every_entry_signature_matches_its_cuda_source() {
        let mut checked = 0;
        for program in Program::ALL {
            for entry in program.entries() {
                let name = entry.name.to_str().unwrap();
                let (kinds, threads) = count_params(program.source(), name);
                let want: Vec<&str> = entry
                    .args
                    .iter()
                    .map(|a| match a {
                        Arg::Ptr | Arg::PtrOpt => "ptr",
                        Arg::I32 => "i32",
                        Arg::I64 => "i64",
                        Arg::F32 => "f32",
                    })
                    .collect();
                assert_eq!(kinds, want, "{name}");
                assert_eq!(
                    threads,
                    entry.block.iter().product::<u32>(),
                    "{name} launch bounds"
                );
                assert!(entry.args.len() <= MAX_ENTRY_ARGUMENTS, "{name}");
                checked += 1;
            }
        }
        assert_eq!(checked, 17);
    }

    #[test]
    fn index_constants_point_at_the_named_entries() {
        let n = |p: Program, i: usize| p.entries()[i].name.to_str().unwrap();
        assert_eq!(n(Program::KvQ4, FWHT256), "leleka_fwht256_f32");
        assert_eq!(n(Program::KvQ4, Q4_APPEND_STEP), "leleka_kv_append_q4_step");
        assert_eq!(
            n(Program::KvQ4, Q4_APPEND_BATCH),
            "leleka_kv_append_q4_batch"
        );
        assert_eq!(n(Program::KvQ4, Q4_GATHER_STEP), "leleka_kv_gather_q4_step");
        assert_eq!(n(Program::KvQ8, Q8_APPEND_STEP), "leleka_kv_append_q8_step");
        assert_eq!(n(Program::KvQ8, Q8_GATHER_STEP), "leleka_kv_gather_q8_step");
        assert_eq!(n(Program::KvStream, STREAM_RESET), "leleka_kv_stream_reset");
        assert_eq!(
            n(Program::KvStream, STREAM_RESOLVE),
            "leleka_kv_stream_resolve"
        );
        assert_eq!(n(Program::KvStream, STREAM_COPY), "leleka_kv_stream_copy");
        assert_eq!(n(Program::KvStream, RING_TABLE), "leleka_kv_ring_table");
        assert_eq!(n(Program::KvStream, COPY_U4), "leleka_kv_copy_u4");
        assert_eq!(
            n(Program::Keyless, KEYLESS_ROUTE),
            "leleka_keyless_route_query"
        );
        assert_eq!(
            n(Program::QsaAttn, ATTN_CHUNK_M2),
            "leleka_qsa_attn_chunk_m2"
        );
        assert_eq!(
            n(Program::QsaAttn, ATTN_CHUNK_M3),
            "leleka_qsa_attn_chunk_m3"
        );
        assert_eq!(
            n(Program::QsaAttn, ATTN_CHUNK_M4),
            "leleka_qsa_attn_chunk_m4"
        );
        assert_eq!(n(Program::QsaAttn, ATTN_MERGE), "leleka_qsa_attn_merge");
        assert_eq!(n(Program::Cvec, CVEC_APPLY), "leleka_cvec_apply");
    }

    #[test]
    fn every_mode_is_off_by_default_and_programs_need_an_explicit_one() {
        let none = OptIn::default();
        assert!(none.is_empty());
        assert_eq!(none.digest_text(), "");
        for program in Program::ALL {
            assert!(!none.enables(program));
            assert_eq!(
                admit(program, &none),
                Err(ExperimentalError::NotEnabled(program.name()))
            );
            assert!(!program.needed_by().is_empty());
        }
        let q4 = OptIn::default().with(Mode::KvQ40);
        assert!(q4.enables(Program::KvQ4) && q4.enables(Program::QsaAttn));
        assert!(
            !q4.enables(Program::KvStream)
                && !q4.enables(Program::Cvec)
                && !q4.enables(Program::KvQ8)
        );
        let k = OptIn::default().with(Mode::KeylessVOnly);
        assert!(
            k.enables(Program::Keyless) && k.enables(Program::KvQ8) && !k.enables(Program::KvQ4)
        );
        assert_eq!(
            OptIn::default()
                .with(Mode::KvStreamed)
                .with(Mode::KvQ40)
                .digest_text(),
            "kv-q4_0,kv-streamed"
        );
        // every mode reaches at least one program, and the names are unique
        for mode in Mode::ALL {
            assert!(
                Program::ALL.iter().any(|p| p.needed_by().contains(&mode)),
                "{mode:?}"
            );
        }
        let names: std::collections::BTreeSet<_> = Mode::ALL.iter().map(|m| m.name()).collect();
        assert_eq!(names.len(), Mode::ALL.len());
    }

    #[test]
    fn sealed_assets_match_their_pins_and_export_every_entry() {
        use crate::sealed_ptx::test_support::{
            assert_nvcc_13_2_86, assert_real_sm120_ptx, one_byte_corrupted, one_byte_longer, one_byte_shorter, with_embedded_nul,
            without_terminator,
        };
        let all = OptIn::NONE
            .with(Mode::KvQ40)
            .with(Mode::KvK8V4)
            .with(Mode::KeylessVOnly)
            .with(Mode::KvStreamed)
            .with(Mode::ControlVectors);
        for program in Program::ALL {
            // Sealed with nvcc 13.2.86 on 2026-10-15; structure and pin only (no numerical claim, GPU load is
            // verified separately by the host smokes).
            let ptx = program.ptx();
            let names = program.entries().iter().map(|e| e.name.to_str().unwrap());
            assert_real_sm120_ptx(program.name(), ptx, names);
            assert_nvcc_13_2_86(program.name(), ptx);
            let pin = program.pin();
            assert_ne!(pin.source_sha256, [0; 32], "{}", program.name());
            assert_ne!(pin.ptx_sha256, [0; 32], "{}", program.name());
            assert_eq!(pin.ptx_sha256, qwen_ffi::sha256(&ptx[..ptx.len() - 1]), "{}", program.name());
            // a program re-synced after the seal (PENDING_RESEAL) keeps its old PTX and refuses to open
            let expected = if PENDING_RESEAL.contains(&program) {
                Err(ExperimentalError::Unpinned(program.name()))
            } else {
                Ok(())
            };
            assert_eq!(admit(program, &all), expected, "{}", program.name());
            // the opt-in gate still comes first
            assert_eq!(
                admit(program, &OptIn::NONE),
                Err(ExperimentalError::NotEnabled(program.name()))
            );
            // the pin guard still refuses every deviation, on synthetic copies of the real PTX
            let refuse = Err(ExperimentalError::Unpinned(program.name()));
            assert_eq!(admit_ptx(program, one_byte_corrupted(ptx), pin), refuse);
            assert_eq!(admit_ptx(program, one_byte_shorter(ptx), pin), refuse);
            assert_eq!(admit_ptx(program, one_byte_longer(ptx), pin), refuse);
            assert_eq!(admit_ptx(program, with_embedded_nul(ptx), pin), refuse);
            assert_eq!(admit_ptx(program, without_terminator(ptx), pin), refuse);
            let mut wrong_digest = *pin;
            wrong_digest.ptx_sha256[0] ^= 1;
            assert_eq!(admit_ptx(program, ptx, &wrong_digest), refuse);
            for zeroed in [
                PtxPin { source_sha256: [0; 32], ..*pin },
                PtxPin { ptx_sha256: [0; 32], ..*pin },
            ] {
                assert_eq!(admit_ptx(program, ptx, &zeroed), refuse);
            }
        }
    }

    #[test]
    fn pending_reseal_lists_exactly_the_unsealed_sources() {
        for program in Program::ALL {
            assert_eq!(
                source_is_sealed(program),
                !PENDING_RESEAL.contains(&program),
                "{}: PENDING_RESEAL and the source digest of the pin disagree (after a server reseal the list must shrink, after a .cu edit without reseal it must grow)",
                program.name()
            );
        }
        for (i, program) in PENDING_RESEAL.iter().enumerate() {
            assert!(
                !PENDING_RESEAL[i + 1..].contains(program),
                "{} listed twice",
                program.name()
            );
        }
    }

    #[test]
    fn a_program_whose_source_is_newer_than_its_ptx_refuses_even_with_a_matching_ptx_digest() {
        let all = OptIn::NONE
            .with(Mode::KvQ40)
            .with(Mode::KvK8V4)
            .with(Mode::KeylessVOnly)
            .with(Mode::KvStreamed)
            .with(Mode::ControlVectors);
        for &program in PENDING_RESEAL {
            // the PTX bytes are the sealed ones and match their digest ...
            assert_eq!(admit_ptx(program, program.ptx(), program.pin()), Ok(()));
            // ... but they were not built from the checked-in source: admit fails closed
            assert!(!source_is_sealed(program));
            assert_eq!(
                admit(program, &all),
                Err(ExperimentalError::Unpinned(program.name()))
            );
        }
    }

    #[test]
    fn a_matching_pin_admits_and_any_difference_refuses() {
        static GOOD: &[u8] = b".version 8.7\n.target sm_120\n\0";
        let pin = PtxPin {
            source_sha256: [1; 32],
            ptx_sha256: qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]),
        };
        assert_eq!(admit_ptx(Program::Cvec, GOOD, &pin), Ok(()));
        let wrong = PtxPin {
            ptx_sha256: [2; 32],
            ..pin
        };
        assert_eq!(
            admit_ptx(Program::Cvec, GOOD, &wrong),
            Err(ExperimentalError::Unpinned("cvec"))
        );
        let half = PtxPin {
            source_sha256: [0; 32],
            ..pin
        };
        assert_eq!(
            admit_ptx(Program::Cvec, GOOD, &half),
            Err(ExperimentalError::Unpinned("cvec"))
        );
        static NO_NUL: &[u8] = b".version 8.7\n";
        let p2 = PtxPin {
            source_sha256: [1; 32],
            ptx_sha256: qwen_ffi::sha256(NO_NUL),
        };
        assert!(admit_ptx(Program::Cvec, NO_NUL, &p2).is_err());
        static EMBEDDED: &[u8] = b"a\0b\0";
        let p3 = PtxPin {
            source_sha256: [1; 32],
            ptx_sha256: qwen_ffi::sha256(b"a\0b"),
        };
        assert!(admit_ptx(Program::Cvec, EMBEDDED, &p3).is_err());
    }

    #[test]
    fn kv_geometry_matches_the_originals_host_wrappers() {
        let s = KvShape::real();
        assert_eq!(fwht_grid(1), Ok([1, 1, 1]));
        assert_eq!(fwht_grid(4), Ok([1, 1, 1]));
        assert_eq!(fwht_grid(5), Ok([2, 1, 1]));
        assert!(fwht_grid(0).is_err());
        assert_eq!(q4_step_grid(&s), Ok([2, 8, 2]));
        assert_eq!(q4_batch_grid(7, &s), Ok([7, 2, 8]));
        assert!(q4_batch_grid(0, &s).is_err());
        // 3 ids * 2 heads * 8 blocks = 48 blocks, 4 per grid block
        assert_eq!(q4_gather_grid(3, &s), Ok([12, 1, 1]));
        assert_eq!(q4_gather_grid(1, &s), Ok([4, 1, 1]));
        assert_eq!(q8_step_grid(&s, true), Ok([2, 4, 2]));
        assert_eq!(q8_step_grid(&s, false), Ok([2, 4, 1]));
        // 5 ids * 2 heads * 64 float4 = 640 threads
        assert_eq!(q8_gather_grid(5, &s), Ok([3, 1, 1]));
        let odd = KvShape { head_dim: 192, ..s };
        assert!(odd.check_q8().is_ok() && odd.check_q4().is_err() && odd.check_attn().is_err());
        assert!(KvShape { head_dim: 100, ..s }.check_q8().is_err());
        assert!(KvShape { kv_heads: 0, ..s }.check_q4().is_err());
        assert!(KvShape { page_size: 0, ..s }.check_q8().is_err());
        assert_eq!(copy_u4_grid(1), Ok([1, 1, 1]));
        assert_eq!(copy_u4_grid(129), Ok([2, 1, 1]));
        assert_eq!(copy_u4_grid(1 << 40), Ok([4096, 1, 1]));
        assert_eq!(attn_chunk_grid(64, &s, 3), Ok([1, 2, 3]));
        assert_eq!(attn_chunk_grid(65, &s, 1), Ok([2, 2, 1]));
        assert_eq!(attn_merge_grid(&s, 4), Ok([24, 4, 1]));
        assert!(attn_chunk_grid(0, &s, 1).is_err() && attn_chunk_grid(64, &s, 65_536).is_err());
        assert_eq!(keyless_grid(3, 24), Ok([72, 1, 1]));
        assert!(keyless_grid(0, 24).is_err());
        assert_eq!(keyless_matrices_bytes(24), 24 * 65_536 * 4);
        assert_eq!(cvec_grid(4, 3, 2560), Ok([4, 3, 1]));
        assert!(
            cvec_grid(4, 3, 4097).is_err()
                && cvec_grid(4, 3, 0).is_err()
                && cvec_grid(0, 3, 2560).is_err()
        );
    }

    #[test]
    fn byte_sizes_agree_with_the_reference_layouts() {
        use leleka_experimental_ref::layout::{KvFormat, kv_pool_bytes, pool_arrays};
        let s = KvShape::real();
        let q = QsaShapes::real();
        let pages = 11;
        let arrays = pool_arrays(KvFormat::Q4_0, &q, pages);
        assert_eq!(arrays[0].bytes, s.q4_bytes(pages));
        assert_eq!(arrays[1].bytes, s.q4_bytes(pages));
        let arrays = pool_arrays(KvFormat::Int8, &q, pages);
        assert_eq!(arrays[0].bytes, s.q8_code_bytes(pages));
        assert_eq!(arrays[2].bytes, s.q8_scale_bytes(pages));
        let k8v4 = pool_arrays(KvFormat::K8V4, &q, pages);
        assert_eq!(
            (k8v4[0].bytes, k8v4[1].bytes, k8v4[2].bytes),
            (
                s.q8_code_bytes(pages),
                s.q8_scale_bytes(pages),
                s.q4_bytes(pages)
            )
        );
        // 576 B per cell and layer for Q4_0, one page = 4 cells
        assert_eq!(
            kv_pool_bytes(KvFormat::Q4_0, &q, pages),
            pages * 4 * 576 + 64
        );
        assert_eq!(s.q4_bytes(pages) * 2, pages * 4 * 576);
        assert_eq!(s.gather_scratch_bytes(2048), 2048 * 2 * 256 * 2);
        assert_eq!(attn_scratch_floats(2048, &s), 32 * 24 * 258 + 64);
        assert_eq!(fwht_bytes(24), 24 * 1024);
        assert_eq!(s.as_qsa(), q);
    }

    #[test]
    fn stream_resolve_guards_are_the_originals() {
        let s = KvShape::real();
        assert_eq!(check_stream_resolve(&s, 5120, 1, 2048), Ok(()));
        assert!(
            matches!(check_stream_resolve(&s, 1023, 1, 8), Err(ExperimentalError::Invalid(m)) if m.contains("fewer slots"))
        );
        assert!(
            matches!(check_stream_resolve(&s, 1024, 8, 4096), Err(ExperimentalError::Invalid(m)) if m.contains("distinct blocks"))
        );
        assert!(check_stream_resolve(&s, 5120, 0, 8).is_err());
        let misaligned = KvShape {
            kv_heads: 1,
            page_size: 1,
            ..s
        };
        assert!(
            matches!(check_stream_resolve(&misaligned, 5120, 1, 8), Err(ExperimentalError::Invalid(m)) if m.contains("16 bytes"))
        );
    }
}
