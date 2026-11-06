//! Pure, platform-independent half of the KAR level-decode closed program:
//! launch geometry, packet layout, argument admission, error type and the
//! fail-closed PTX pin. Nothing here touches CUDA, so it is unit-tested on any
//! host. The Linux-gated driver half is `kar_decode_levels_gpu`.
//!
//! The authoritative CPU specification of the kernel is
//! `leleka_model_format::kar_kernel_model`; the runtime crate cross-checks
//! this module against it. The CUDA source is `kar_decode_levels.cu`.
//!
//! STATUS: the kernel was compiled with nvcc 13.2.86 and sealed on 2026-10-15;
//! `KAR_DECODE_LEVELS_PIN` matches the checked-in source and PTX, and `admit_ptx`
//! still refuses a zero pin, malformed bytes or a digest mismatch. GPU load is
//! verified separately by the host smokes; no numerical claim is made here.

use crate::{Context, Error, combine, qwen_ffi};
use std::{ffi::CStr, fmt};

pub const MIN_LEVEL: u32 = 2;
pub const MAX_LEVEL: u32 = 5;
pub const BLOCK_THREADS: u32 = 256;
/// Largest element range of one launch (kar_expert.cu bound `hidden * ff`).
pub const MAX_RANGE_ELEMENTS: u64 = 16_777_216;
pub const MAX_TOKENS: u32 = 8;
pub const MAX_COLUMNS: u64 = 1 << 20;
pub const BOOK_REGION_BYTES: u64 = 64;
pub const PACKET_ALIGN: u64 = 16;
/// One device status word.
pub const STATUS_BYTES: usize = 4;
pub const STATUS_BAD_ARGUMENT: u32 = 1;
pub const STATUS_NONFINITE_INPUT: u32 = 2;
pub const STATUS_NONFINITE_OUTPUT: u32 = 4;

pub const ENTRY_DECODE: &CStr = c"leleka_kar_decode_levels_f32";
pub const ENTRY_MULTIPLY: &CStr = c"leleka_kar_multiply_f32";
pub const ENTRY_SWIGLU: &CStr = c"leleka_kar_swiglu_f32";
/// Largest SwiGLU width (the expert intermediate size) of one launch.
pub const MAX_SWIGLU_VALUES: u64 = 1 << 20;

/// Frozen-asset bytes plus the single ABI NUL, like every other fixed asset.
pub static KAR_DECODE_LEVELS_PTX: &[u8] = concat!(include_str!("kar_decode_levels.ptx"), "\0").as_bytes();

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KarDecodeError {
    /// Argument or geometry rejected before any driver use.
    Invalid(&'static str),
    /// The PTX asset is not pinned (all-zero digests) or its bytes differ.
    Unpinned,
    /// The device reported one or more status bits.
    DeviceStatus(u32),
    /// A decoded or multiplied value read back non-finite.
    NonFinite,
    Driver(Error),
}
impl fmt::Display for KarDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Unpinned => f.write_str("KAR level-decode PTX is not pinned (TODO-ROOT)"),
            Self::DeviceStatus(bits) => write!(f, "KAR level-decode device status {bits:#x}"),
            Self::NonFinite => f.write_str("KAR level-decode produced a non-finite value"),
            Self::Driver(error) => write!(f, "{error}"),
        }
    }
}
impl std::error::Error for KarDecodeError {}
impl From<Error> for KarDecodeError {
    fn from(error: Error) -> Self {
        Self::Driver(error)
    }
}
pub type Result<T> = std::result::Result<T, KarDecodeError>;
fn invalid<T>(message: &'static str) -> Result<T> {
    Err(KarDecodeError::Invalid(message))
}
fn round_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

// -------------------------------------------------------------------- pin

/// Producer pin for the single offline-compiled asset. Computing a hash is
/// not qualification; only Root freezes real values after a GPU smoke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtxPin {
    pub source_sha256: [u8; 32],
    /// SHA-256 of the PTX file bytes excluding the terminating NUL.
    pub ptx_sha256: [u8; 32],
}
/// TODO-ROOT: freeze after `nvcc` build and the `#[ignore]d` GPU smoke.
pub const KAR_DECODE_LEVELS_PIN: PtxPin = PtxPin {
    source_sha256: [
        19, 150, 144, 13, 105, 87, 184, 78, 93, 160, 43, 71, 157, 11, 101, 150, 134, 16, 117, 250, 161, 60, 121, 117,
        131, 93, 199, 90, 90, 111, 127, 126,
    ],
    ptx_sha256: [
        236, 105, 119, 135, 224, 0, 83, 16, 0, 94, 177, 105, 167, 88, 49, 94, 181, 80, 58, 199, 103, 26, 56, 73, 94,
        234, 234, 244, 251, 42, 142, 201,
    ],
};

/// Fail closed: zero pins, malformed bytes or a digest mismatch all refuse.
pub fn admit_ptx(ptx: &'static [u8], pin: &PtxPin) -> Result<()> {
    if pin.source_sha256 == [0; 32] || pin.ptx_sha256 == [0; 32] {
        return Err(KarDecodeError::Unpinned);
    }
    if ptx.len() < 2 || ptx.last() != Some(&0) || ptx[..ptx.len() - 1].contains(&0) || !ptx.is_ascii() {
        return Err(KarDecodeError::Unpinned);
    }
    if qwen_ffi::sha256(&ptx[..ptx.len() - 1]) != pin.ptx_sha256 {
        return Err(KarDecodeError::Unpinned);
    }
    Ok(())
}

// --------------------------------------------------------------- geometry

/// Everything the decode kernel needs besides its three pointers. The staged
/// plane count always equals `level` (only the planes used are copied).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeGeometry {
    pub level: u32,
    pub group: u32,
    pub count: u32,
    pub head32: u32,
    pub head_group: u32,
    pub scales_offset: u32,
    pub planes_offset: u32,
    pub plane_stride_words: u32,
    pub window_words: u32,
    pub window_groups: u32,
    pub packet_bytes: u32,
}

impl DecodeGeometry {
    /// Derive the window layout for elements `[start, start + count)` of a
    /// record with `group` weights per scale, at runtime `level`. Records'
    /// own bounds (`n_elements`, dial, stored planes) are checked upstream by
    /// the model-format planner; this checks only what the kernel relies on.
    pub fn for_window(level: u32, group: u32, start: u64, count: u64) -> Result<Self> {
        Self::check_window_args(level, group, count)?;
        let Some(end) = start.checked_add(count) else {
            return invalid("KAR decode range overflows");
        };
        let group_u64 = u64::from(group);
        let window_words = end.div_ceil(32) - start / 32;
        let window_groups = end.div_ceil(group_u64) - start / group_u64;
        let (planes_offset, plane_stride_words, packet_bytes) =
            Self::packet_layout(level, window_words, window_groups)?;
        Ok(Self {
            level,
            group,
            count: count as u32,
            head32: (start % 32) as u32,
            head_group: (start % group_u64) as u32,
            scales_offset: BOOK_REGION_BYTES as u32,
            planes_offset: planes_offset as u32,
            plane_stride_words: plane_stride_words as u32,
            window_words: window_words as u32,
            window_groups: window_groups as u32,
            packet_bytes: packet_bytes as u32,
        })
    }

    fn check_window_args(level: u32, group: u32, count: u64) -> Result<()> {
        if !(MIN_LEVEL..=MAX_LEVEL).contains(&level) {
            return invalid("KAR level must be 2..=5");
        }
        if group == 0 || group > 1024 || !group.is_multiple_of(32) {
            return invalid("KAR group must be a multiple of 32 in 32..=1024");
        }
        if count == 0 || count > MAX_RANGE_ELEMENTS {
            return invalid("KAR decode count must be 1..=16,777,216");
        }
        Ok(())
    }

    /// (planes offset, plane stride in words, packet bytes) of a window of the given extent.
    fn packet_layout(level: u32, window_words: u64, window_groups: u64) -> Result<(u64, u64, u64)> {
        let planes_offset = round_up(BOOK_REGION_BYTES + window_groups * 2, PACKET_ALIGN);
        let plane_stride_words = round_up(window_words, 4);
        let packet_bytes = planes_offset + u64::from(level) * plane_stride_words * 4;
        if packet_bytes > u64::from(u32::MAX >> 1) {
            return invalid("KAR packet exceeds 2 GiB");
        }
        Ok((planes_offset, plane_stride_words, packet_bytes))
    }

    /// The device argument guard, evaluated on the host in 64-bit arithmetic.
    pub fn validate(&self) -> Result<()> {
        let level = u64::from(self.level);
        let count = u64::from(self.count);
        let group = u64::from(self.group);
        if !(u64::from(MIN_LEVEL)..=u64::from(MAX_LEVEL)).contains(&level) {
            return invalid("KAR level must be 2..=5");
        }
        if count == 0 || count > MAX_RANGE_ELEMENTS {
            return invalid("KAR decode count must be 1..=16,777,216");
        }
        if group == 0 || group > 1024 || !group.is_multiple_of(32) {
            return invalid("KAR group must be a multiple of 32 in 32..=1024");
        }
        self.check_layout(group)?;
        self.check_coverage(level, count, group)
    }

    fn check_layout(&self, group: u64) -> Result<()> {
        if self.head32 >= 32
            || u64::from(self.head_group) >= group
            || !self.scales_offset.is_multiple_of(2)
            || !self.planes_offset.is_multiple_of(4)
            || !self.plane_stride_words.is_multiple_of(4)
            || self.window_words > self.plane_stride_words
            || u64::from(self.packet_bytes) < BOOK_REGION_BYTES
        {
            return invalid("KAR packet layout is misaligned or inconsistent");
        }
        Ok(())
    }

    fn check_coverage(&self, level: u64, count: u64, group: u64) -> Result<()> {
        let words_needed = (u64::from(self.head32) + count).div_ceil(32);
        let groups_needed = (u64::from(self.head_group) + count - 1) / group + 1;
        if words_needed > u64::from(self.window_words)
            || groups_needed > u64::from(self.window_groups)
            || u64::from(self.scales_offset) + 2 * u64::from(self.window_groups) > u64::from(self.packet_bytes)
            || u64::from(self.planes_offset) + level * u64::from(self.plane_stride_words) * 4
                > u64::from(self.packet_bytes)
        {
            return invalid("KAR packet regions do not cover the requested window");
        }
        Ok(())
    }

    pub fn grid(&self) -> u32 {
        self.count.div_ceil(BLOCK_THREADS)
    }
    pub fn packet_len(&self) -> usize {
        self.packet_bytes as usize
    }
    pub fn output_len(&self) -> usize {
        self.count as usize * 4
    }

    /// Scalar kernel arguments after the three pointers, in kernel order.
    #[allow(dead_code)] // consumed by the Linux-gated launcher
    pub(crate) fn scalars(&self) -> [u32; 12] {
        [
            self.level,
            self.level, // staged planes: only `level` planes are staged
            self.count,
            self.head32,
            self.head_group,
            self.group,
            self.scales_offset,
            self.planes_offset,
            self.plane_stride_words,
            self.window_words,
            self.window_groups,
            self.packet_bytes,
        ]
    }
}

/// Row-multiply shape: `weights` is `[rows][columns]` F32, `input` is
/// `[tokens][columns]`, `output` is `[tokens][rows]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiplyGeometry {
    pub columns: u32,
    pub rows: u32,
    pub tokens: u32,
}
impl MultiplyGeometry {
    pub fn validate(&self) -> Result<()> {
        if self.columns == 0
            || self.rows == 0
            || self.tokens == 0
            || self.tokens > MAX_TOKENS
            || u64::from(self.columns) > MAX_COLUMNS
            || u64::from(self.columns) * u64::from(self.rows) > MAX_RANGE_ELEMENTS
        {
            return invalid("KAR multiply shape is outside the bounded geometry");
        }
        Ok(())
    }
    pub fn weights_len(&self) -> usize {
        self.columns as usize * self.rows as usize * 4
    }
    pub fn input_len(&self) -> usize {
        self.columns as usize * self.tokens as usize * 4
    }
    pub fn output_len(&self) -> usize {
        self.rows as usize * self.tokens as usize * 4
    }
}

/// The three loaded entries of the closed program, cached per context like
/// every other fixed kernel (the module is unloaded by `Context::close`).
#[derive(Clone, Copy)]
pub(crate) struct KarLevelsKernels {
    pub module: crate::ffi::ModuleHandle,
    pub decode: crate::ffi::FunctionHandle,
    pub multiply: crate::ffi::FunctionHandle,
    pub swiglu: crate::ffi::FunctionHandle,
}

impl Context<'_> {
    /// Unload the cached KAR level-decode module, taking the slot before the
    /// single attempt. A poisoned context only retains the driver.
    pub(crate) fn unload_kar_levels(&self) -> crate::Result<()> {
        let Some(kernels) = self.kar_levels.take() else {
            return Ok(());
        };
        if self.poisoned.get() {
            std::mem::forget(std::rc::Rc::clone(&self.driver.api));
            return Ok(());
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let unload = self.driver.api.unload(kernels.module);
        if unload.is_err() {
            self.poisoned.set(true);
            std::mem::forget(std::rc::Rc::clone(&self.driver.api));
        }
        combine(unload, guard.finish())
    }
}

/// Shapes of one routed expert FFN: `gate`/`up` map `hidden -> ff`, `down`
/// maps `ff -> hidden`; each matrix is `[rows][columns]` row major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    pub hidden: u32,
    pub ff: u32,
}
impl ExpertShape {
    /// Check three decode windows against one expert's shape and return it.
    pub fn from_matrices(gate: &MultiplyGeometry, up: &MultiplyGeometry, down: &MultiplyGeometry) -> Result<Self> {
        for g in [gate, up, down] {
            g.validate()?;
            if g.tokens != 1 {
                return invalid("KAR expert FFN runs one token at a time");
            }
        }
        if gate != up
            || down.columns != gate.rows
            || down.rows != gate.columns
            || u64::from(gate.rows) > MAX_SWIGLU_VALUES
        {
            return invalid("KAR expert gate/up/down shapes are inconsistent");
        }
        Ok(Self { hidden: gate.columns, ff: gate.rows })
    }
}

/// Interpret a status word read back from the device.
pub fn check_status(bits: u32) -> Result<()> {
    if bits == 0 { Ok(()) } else { Err(KarDecodeError::DeviceStatus(bits)) }
}

#[cfg(test)]
mod tests;
