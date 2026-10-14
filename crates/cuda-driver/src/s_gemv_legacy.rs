//! Pure half of the Original legacy S-form GEMV kernels (`s_gemv.cu`, `s2_gemv.cu`, `s2_gemv_quads.cu`, `s2_gemv_q8.cu`,
//! `s2_gemv_fast.cu`): the host launchers' admission rules and launch geometry, and CPU models of the kernels' summation
//! order. CUDA source: `s_gemv_legacy.cu`, executed on the host shim by `oracle/drivers/s_gemv_legacy.cpp` against an FP64
//! reference; the golden fixture `oracle/fixtures/s_gemv_legacy_golden.json` (inputs and shim-kernel outputs) is checked
//! bit-exactly by the models here.
//!
//! Canonical S-form (docs/pack-format.md): `value = cb[code] * scale + offset`, `y[o] = sum_i value[o][i] * x[i]`; a
//! tensor is `[n_in, n_out]` with `n_in` contiguous, row `o` holds `n_in / (8 / bits)` code bytes and `n_in / group`
//! scales (and offsets when the form has them). Activations are fp16, `block_q8_K` (292 B / 256 elements) or `block_q8_0`
//! (34 B / 32 elements).
//!
//! No Rust GPU owner launches these yet (they are the legacy path: the production S-form packs go through the MMQ/native
//! kernels). The planners below are what such an owner calls before `Module::launch`; each returns `Err` where the Original
//! launcher printed to stderr and called `std::exit(1)`, and `Ok(None)` where it returned early (`n_in <= 0 || n_out <= 0`).
//!
//! Checks stricter than the Original (all fail-closed, none changes a result the Original would have computed correctly):
//! the split/quads/q8/fast launchers also require a power-of-two `threads_per_row` in `1..=1024` (the in-kernel tree
//! reduction silently drops partial sums otherwise), and `s_gemv_split` also requires `n_in % group_elems == 0` and an
//! offset pointer when the form has one (the Original checked these only in `s_gemv`).

pub const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
pub const Q8K_BLOCK_BYTES: usize = 292;
pub const Q8K_BLOCK_ELEMS: usize = 256;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const S2_QK: i64 = 64;
/// `MAX_SHARED_HALVES` of `s2_gemv_fast.cu`: halves of `x` the staged variant keeps in shared memory.
pub const S2_FAST_MAX_SHARED_HALVES: i64 = 4096;
/// Original build flags (none of these files is in CMakeLists' fast-math list).
pub const NVCC_FLAGS: &[&str] = &["-ptx", "-O3", "-arch=sm_120"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    /// `code + bias`, the bias applied in the integer domain.
    Affine = 0,
    /// The non-linear `kvalues_iq4nl` table, indexed by the low 4 bits.
    Iq4Nl = 1,
}

/// `SForm` of s_gemv.hpp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SForm {
    pub code_bits: i32,
    pub code_bias: i32,
    pub group_elems: i32,
    pub codebook: Codebook,
    pub has_offset: bool,
    /// 0 = Q8_0, 1 = Q8_K (`vec_dot_type`); carried, never derived.
    pub act_kind: i32,
}
impl Default for SForm {
    fn default() -> Self {
        Self { code_bits: 2, code_bias: -1, group_elems: 64, codebook: Codebook::Affine, has_offset: false, act_kind: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    SGemv(u8),
    SGemvSplit(u8),
    SGemvQ8k(u8),
    SGemvQ8kSplit(u8),
    SGemvQ80Split(u8),
    S2Gemv,
    S2GemvQuads,
    S2GemvQ8,
    S2GemvFastStaged,
    S2GemvFastUnstaged,
}
impl Kernel {
    /// Export name in `s_gemv_legacy.cu` / its PTX.
    pub fn entry(self) -> &'static str {
        match self {
            Self::SGemv(2) => "leleka_s_gemv_2",
            Self::SGemv(4) => "leleka_s_gemv_4",
            Self::SGemv(8) => "leleka_s_gemv_8",
            Self::SGemvSplit(2) => "leleka_s_gemv_split_2",
            Self::SGemvSplit(4) => "leleka_s_gemv_split_4",
            Self::SGemvSplit(8) => "leleka_s_gemv_split_8",
            Self::SGemvQ8k(4) => "leleka_s_gemv_q8k_4",
            Self::SGemvQ8k(8) => "leleka_s_gemv_q8k_8",
            Self::SGemvQ8kSplit(4) => "leleka_s_gemv_q8k_split_4",
            Self::SGemvQ8kSplit(8) => "leleka_s_gemv_q8k_split_8",
            Self::SGemvQ80Split(4) => "leleka_s_gemv_q8_0_split_4",
            Self::SGemvQ80Split(8) => "leleka_s_gemv_q8_0_split_8",
            Self::S2Gemv => "leleka_s2_gemv",
            Self::S2GemvQuads => "leleka_s2_gemv_quads",
            Self::S2GemvQ8 => "leleka_s2_gemv_q8",
            Self::S2GemvFastStaged => "leleka_s2_gemv_fast_staged",
            Self::S2GemvFastUnstaged => "leleka_s2_gemv_fast_unstaged",
            _ => unreachable!("planners only construct widths the entry table has"),
        }
    }
    /// Every entry the module exports.
    pub const ALL_ENTRIES: [&'static str; 17] = [
        "leleka_s_gemv_2",
        "leleka_s_gemv_4",
        "leleka_s_gemv_8",
        "leleka_s_gemv_split_2",
        "leleka_s_gemv_split_4",
        "leleka_s_gemv_split_8",
        "leleka_s_gemv_q8k_4",
        "leleka_s_gemv_q8k_8",
        "leleka_s_gemv_q8k_split_4",
        "leleka_s_gemv_q8k_split_8",
        "leleka_s_gemv_q8_0_split_4",
        "leleka_s_gemv_q8_0_split_8",
        "leleka_s2_gemv",
        "leleka_s2_gemv_quads",
        "leleka_s2_gemv_q8",
        "leleka_s2_gemv_fast_staged",
        "leleka_s2_gemv_fast_unstaged",
    ];
}

/// Everything a caller needs to launch: the entry, the geometry and the `group_shift` argument (log2 of the group; 0 where
/// the kernel takes `group_elems` instead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kernel: Kernel,
    pub launch: Launch,
    pub group_shift: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// "<who>: n_in <n> is not a multiple of group_elems <g>"
    NInNotGroupMultiple { who: &'static str, n_in: i64, group: i32 },
    /// "s_gemv: form says has_offset but offset is null"
    OffsetMissing { who: &'static str },
    /// "s_gemv: unsupported code_bits <b>"
    UnsupportedCodeBits { who: &'static str, bits: i32 },
    /// "s_gemv_q8k: code_bits <b> has no Q8_K contract (S2 uses Q8_0; see docs/activation-contract.md)" and the Q8_0 twin
    NoActivationContract { who: &'static str, bits: i32 },
    /// "<who>: n_in <n> is not a multiple of the Q8_K block 256" (or of 32 for Q8_0 / the S2 launchers' 64 / 4)
    NInNotBlockMultiple { who: &'static str, n_in: i64, block: i64 },
    /// "<who>: group_elems must be a power of two, got <g>"
    GroupNotPowerOfTwo { who: &'static str, group: i32 },
    /// "<who>: group_elems <g> is not a multiple of <m>" (4 for the fp16 split kernel, 16 for the Q8 kernels)
    GroupNotMultiple { who: &'static str, group: i32, multiple: i32 },
    /// "s_gemv_split: threads_per_row must be a power of two in 1..1024, got <t>" (also stricter-than-Original for s2_*)
    ThreadsPerRow { who: &'static str, threads: i32 },
    /// "s2_gemv_fast: n_in <n> exceeds the 4096-half shared staging limit"
    StagingLimit { n_in: i64 },
    /// `(unsigned) n_out` would truncate (the grid is one block per row, or ceil(n_out / rows-per-block) blocks).
    GridTooLarge { who: &'static str, n_out: i64 },
}
impl Error {
    pub fn message(&self) -> String {
        match self {
            Self::NInNotGroupMultiple { who, n_in, group } => format!("{who}: n_in {n_in} is not a multiple of group_elems {group}"),
            Self::OffsetMissing { who } => format!("{who}: form says has_offset but offset is null"),
            Self::UnsupportedCodeBits { who, bits } => format!("{who}: unsupported code_bits {bits}"),
            Self::NoActivationContract { who, bits } => format!("{who}: code_bits {bits} has no activation contract for this kernel"),
            Self::NInNotBlockMultiple { who, n_in, block } => format!("{who}: n_in {n_in} is not a multiple of {block}"),
            Self::GroupNotPowerOfTwo { who, group } => format!("{who}: group_elems must be a power of two, got {group}"),
            Self::GroupNotMultiple { who, group, multiple } => format!("{who}: group_elems {group} is not a multiple of {multiple}"),
            Self::ThreadsPerRow { who, threads } => format!("{who}: threads_per_row must be a power of two in 1..1024, got {threads}"),
            Self::StagingLimit { n_in } => {
                format!("s2_gemv_fast: n_in {n_in} exceeds the {S2_FAST_MAX_SHARED_HALVES}-half shared staging limit")
            }
            Self::GridTooLarge { who, n_out } => format!("{who}: n_out {n_out} does not fit a CUDA grid dimension"),
        }
    }
}

fn grid_for(who: &'static str, blocks: i64) -> Result<u32, Error> {
    u32::try_from(blocks).map_err(|_| Error::GridTooLarge { who, n_out: blocks })
}
fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}
fn group_shift_of(group: i32) -> i32 {
    let mut s = 0;
    while (1i32 << s) < group {
        s += 1;
    }
    s
}
fn check_tpr(who: &'static str, tpr: i32) -> Result<(), Error> {
    if tpr < 1 || tpr > 1024 || (tpr & (tpr - 1)) != 0 { Err(Error::ThreadsPerRow { who, threads: tpr }) } else { Ok(()) }
}
fn bits_u8(who: &'static str, bits: i32, allowed: &[i32], contract: bool) -> Result<u8, Error> {
    if allowed.contains(&bits) {
        Ok(bits as u8)
    } else if contract {
        Err(Error::NoActivationContract { who, bits })
    } else {
        Err(Error::UnsupportedCodeBits { who, bits })
    }
}

/// `s_gemv`: one thread per output row, 128 threads, `ceil(n_out / 128)` blocks. `offset_present` is `offset != nullptr`.
pub fn plan_s_gemv(n_in: i64, n_out: i64, form: &SForm, offset_present: bool) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s_gemv";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if form.group_elems <= 0 || n_in % form.group_elems as i64 != 0 {
        return Err(Error::NInNotGroupMultiple { who: WHO, n_in, group: form.group_elems });
    }
    if form.has_offset && !offset_present {
        return Err(Error::OffsetMissing { who: WHO });
    }
    let bits = bits_u8(WHO, form.code_bits, &[2, 4, 8], false)?;
    let grid = grid_for(WHO, ceil_div(n_out, 128))?;
    Ok(Some(Plan { kernel: Kernel::SGemv(bits), launch: Launch { grid: [grid, 1, 1], block: [128, 1, 1], dynamic_shared: 0 }, group_shift: 0 }))
}

/// `s_gemv_split` / `s_gemv_split_async`: one block of `threads_per_row` threads per row, `threads_per_row * 4` bytes of
/// dynamic shared memory for the reduction tree.
pub fn plan_s_gemv_split(n_in: i64, n_out: i64, form: &SForm, threads_per_row: i32, offset_present: bool) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s_gemv_split";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    check_tpr(WHO, threads_per_row)?;
    if form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0 {
        return Err(Error::GroupNotPowerOfTwo { who: WHO, group: form.group_elems });
    }
    if form.group_elems % 4 != 0 {
        return Err(Error::GroupNotMultiple { who: WHO, group: form.group_elems, multiple: 4 });
    }
    if n_in % form.group_elems as i64 != 0 {
        return Err(Error::NInNotGroupMultiple { who: WHO, n_in, group: form.group_elems });
    }
    if form.has_offset && !offset_present {
        return Err(Error::OffsetMissing { who: WHO });
    }
    let bits = bits_u8(WHO, form.code_bits, &[2, 4, 8], false)?;
    let grid = grid_for(WHO, n_out)?;
    Ok(Some(Plan {
        kernel: Kernel::SGemvSplit(bits),
        launch: Launch { grid: [grid, 1, 1], block: [threads_per_row as u32, 1, 1], dynamic_shared: threads_per_row as u32 * 4 },
        group_shift: group_shift_of(form.group_elems),
    }))
}

fn q8_form_ok(who: &'static str, form: &SForm, n_in: i64) -> Result<(), Error> {
    if form.group_elems <= 0 || n_in % form.group_elems as i64 != 0 {
        return Err(Error::NInNotGroupMultiple { who, n_in, group: form.group_elems });
    }
    if n_in % Q8K_BLOCK_ELEMS as i64 != 0 {
        return Err(Error::NInNotBlockMultiple { who, n_in, block: Q8K_BLOCK_ELEMS as i64 });
    }
    Ok(())
}

/// `s_gemv_q8k`: thread per row, Q8_K activation, 4- and 8-bit forms only (S2 uses Q8_0). 128 threads.
pub fn plan_s_gemv_q8k(n_in: i64, n_out: i64, form: &SForm) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s_gemv_q8k";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    q8_form_ok(WHO, form, n_in)?;
    let bits = bits_u8(WHO, form.code_bits, &[4, 8], true)?;
    let grid = grid_for(WHO, ceil_div(n_out, 128))?;
    Ok(Some(Plan { kernel: Kernel::SGemvQ8k(bits), launch: Launch { grid: [grid, 1, 1], block: [128, 1, 1], dynamic_shared: 0 }, group_shift: 0 }))
}

/// `s_gemv_q8k_split`: one warp per row, 256 threads (8 rows per block), Q8_K activation.
pub fn plan_s_gemv_q8k_split(n_in: i64, n_out: i64, form: &SForm) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s_gemv_q8k_split";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    q8_form_ok(WHO, form, n_in)?;
    let shift = group_shift_of(form.group_elems);
    if (1i32 << shift) != form.group_elems {
        return Err(Error::GroupNotPowerOfTwo { who: WHO, group: form.group_elems });
    }
    if form.group_elems % 16 != 0 {
        return Err(Error::GroupNotMultiple { who: WHO, group: form.group_elems, multiple: 16 });
    }
    let bits = bits_u8(WHO, form.code_bits, &[4, 8], true)?;
    let grid = grid_for(WHO, ceil_div(n_out, 8))?;
    Ok(Some(Plan { kernel: Kernel::SGemvQ8kSplit(bits), launch: Launch { grid: [grid, 1, 1], block: [256, 1, 1], dynamic_shared: 0 }, group_shift: shift }))
}

/// `s_gemv_q8_0_split`: the same warp-per-row kernel over `block_q8_0` activations (`n_in % 32 == 0` only).
pub fn plan_s_gemv_q8_0_split(n_in: i64, n_out: i64, form: &SForm) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s_gemv_q8_0_split";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % Q8_0_BLOCK_ELEMS as i64 != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: Q8_0_BLOCK_ELEMS as i64 });
    }
    if form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0 {
        return Err(Error::GroupNotPowerOfTwo { who: WHO, group: form.group_elems });
    }
    if form.group_elems % 16 != 0 {
        return Err(Error::GroupNotMultiple { who: WHO, group: form.group_elems, multiple: 16 });
    }
    let bits = bits_u8(WHO, form.code_bits, &[4, 8], true)?;
    let grid = grid_for(WHO, ceil_div(n_out, 8))?;
    Ok(Some(Plan {
        kernel: Kernel::SGemvQ80Split(bits),
        launch: Launch { grid: [grid, 1, 1], block: [256, 1, 1], dynamic_shared: 0 },
        group_shift: group_shift_of(form.group_elems),
    }))
}

/// `s2_gemv`: the naive S2 kernel, 128 threads per block.
pub fn plan_s2_gemv(n_in: i64, n_out: i64) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % S2_QK != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: S2_QK });
    }
    let grid = grid_for(WHO, ceil_div(n_out, 128))?;
    Ok(Some(Plan { kernel: Kernel::S2Gemv, launch: Launch { grid: [grid, 1, 1], block: [128, 1, 1], dynamic_shared: 0 }, group_shift: 0 }))
}

/// `s2_gemv_quads`: one block per row; the Original only checks `n_in % 4`.
pub fn plan_s2_gemv_quads(n_in: i64, n_out: i64, threads_per_row: i32) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv_quads";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % 4 != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: 4 });
    }
    check_tpr(WHO, threads_per_row)?;
    let grid = grid_for(WHO, n_out)?;
    Ok(Some(Plan {
        kernel: Kernel::S2GemvQuads,
        launch: Launch { grid: [grid, 1, 1], block: [threads_per_row as u32, 1, 1], dynamic_shared: threads_per_row as u32 * 4 },
        group_shift: 0,
    }))
}

/// `s2_gemv_q8`: S2 weights, `block_q8_0` activations; `n_in` a multiple of 64 (hence of 32).
pub fn plan_s2_gemv_q8(n_in: i64, n_out: i64, threads_per_row: i32) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv_q8";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % 32 != 0 || n_in % S2_QK != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: S2_QK });
    }
    check_tpr(WHO, threads_per_row)?;
    let grid = grid_for(WHO, n_out)?;
    Ok(Some(Plan {
        kernel: Kernel::S2GemvQ8,
        launch: Launch { grid: [grid, 1, 1], block: [threads_per_row as u32, 1, 1], dynamic_shared: threads_per_row as u32 * 4 },
        group_shift: 0,
    }))
}

/// `s2_gemv_fast` (measured negative in the Original; kept as the experiment record, not a fast path). The constant code
/// table is static in the PTX, so there is no `ensure_lut` step. Dynamic shared memory: `threads_per_row * 4` plus, when
/// `x` is staged, `4096 * 2` bytes in front.
pub fn plan_s2_gemv_fast(n_in: i64, n_out: i64, threads_per_row: i32, stage_x: bool) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s2_gemv_fast";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    if n_in % 4 != 0 || n_in % S2_QK != 0 {
        return Err(Error::NInNotBlockMultiple { who: WHO, n_in, block: S2_QK });
    }
    check_tpr(WHO, threads_per_row)?;
    if stage_x && n_in > S2_FAST_MAX_SHARED_HALVES {
        return Err(Error::StagingLimit { n_in });
    }
    let grid = grid_for(WHO, n_out)?;
    let smem = if stage_x { S2_FAST_MAX_SHARED_HALVES as u32 * 2 } else { 0 } + threads_per_row as u32 * 4;
    Ok(Some(Plan {
        kernel: if stage_x { Kernel::S2GemvFastStaged } else { Kernel::S2GemvFastUnstaged },
        launch: Launch { grid: [grid, 1, 1], block: [threads_per_row as u32, 1, 1], dynamic_shared: smem },
        group_shift: 0,
    }))
}

// ---- CPU models -------------------------------------------------------------------------------------------------------

/// binary16 bits to f32 (exact).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Code of element `e` of a row: `(c[e / per] >> ((e % per) * bits)) & mask`.
pub fn code_at(row_codes: &[u8], bits: u32, e: usize) -> u32 {
    let per = (8 / bits) as usize;
    ((row_codes[e / per] as u32) >> ((e % per) as u32 * bits)) & ((1u32 << bits) - 1)
}
/// Pack raw codes (each `< 2^bits`) little-endian within each byte.
pub fn pack_codes(raw: &[u8], bits: u32) -> Vec<u8> {
    let per = (8 / bits) as usize;
    let mut out = vec![0u8; raw.len() / per];
    for (e, &c) in raw.iter().enumerate() {
        out[e / per] |= c << ((e % per) as u32 * bits);
    }
    out
}
/// `decode_tbl`: the integer code mapped to a weight before scale/offset.
pub fn decode(code: u32, bias: i32, codebook: Codebook) -> f32 {
    match codebook {
        Codebook::Iq4Nl => IQ4NL[(code & 0x0f) as usize] as f32,
        Codebook::Affine => (code as i32 + bias) as f32,
    }
}

/// `block_q8_K` activation to f32 values (`d * q`, the single f32 multiply the kernels perform).
pub fn q8k_dequant(buf: &[u8], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let blk = &buf[(i / Q8K_BLOCK_ELEMS) * Q8K_BLOCK_BYTES..];
            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            d * (blk[4 + i % Q8K_BLOCK_ELEMS] as i8) as f32
        })
        .collect()
}
/// `block_q8_0` activation to f32 values.
pub fn q8_0_dequant(buf: &[u8], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let blk = &buf[(i / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES..];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            d * (blk[2 + i % Q8_0_BLOCK_ELEMS] as i8) as f32
        })
        .collect()
}

/// A weight matrix in S-form with its row geometry.
pub struct Weights<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [f32],
    pub offset: Option<&'a [f32]>,
    pub form: SForm,
    pub n_in: usize,
    pub n_out: usize,
}
impl Weights<'_> {
    fn per(&self) -> usize {
        (8 / self.form.code_bits) as usize
    }
    fn row_codes(&self, o: usize) -> &[u8] {
        let n = self.n_in / self.per();
        &self.codes[o * n..(o + 1) * n]
    }
    /// `decode(code) * d + b` for element `e` of row `o`, exactly the kernels' expression (two roundings).
    fn weight(&self, o: usize, e: usize) -> f32 {
        let g = o * (self.n_in / self.form.group_elems as usize) + e / self.form.group_elems as usize;
        let d = self.scales[g];
        let b = self.offset.map_or(0.0, |off| off[g]);
        decode(code_at(self.row_codes(o), self.form.code_bits as u32, e), self.form.code_bias, self.form.codebook) * d + b
    }
}

/// FP64 specification: `y[o] = sum_i w[o][i] * x[i]`.
pub fn reference_f64(w: &Weights, x: &[f32]) -> Vec<f64> {
    (0..w.n_out).map(|o| (0..w.n_in).map(|e| w.weight(o, e) as f64 * x[e] as f64).sum()).collect()
}
/// Literal model of `s_gemv_kernel` / `s2_gemv_kernel`: one accumulator, group by group.
pub fn naive_f32(w: &Weights, x: &[f32]) -> Vec<f32> {
    (0..w.n_out)
        .map(|o| {
            let mut acc = 0.0f32;
            for e in 0..w.n_in {
                acc += w.weight(o, e) * x[e];
            }
            acc
        })
        .collect()
}
/// Literal model of `s_gemv_split_kernel`: per thread a stride of QE=4 consecutive elements into four accumulators,
/// `(a0+a1)+(a2+a3)`, then the shared-memory tree `step = tpr/2 .. 1`.
pub fn split_f32(w: &Weights, x: &[f32], tpr: usize) -> Vec<f32> {
    const QE: usize = 4;
    (0..w.n_out)
        .map(|o| {
            let mut partial = vec![0.0f32; tpr];
            for (tid, slot) in partial.iter_mut().enumerate() {
                let mut a = [0.0f32; QE];
                let mut i = tid * QE;
                while i + QE <= w.n_in {
                    for k in 0..QE {
                        a[k] += w.weight(o, i + k) * x[i + k];
                    }
                    i += tpr * QE;
                }
                while i < w.n_in {
                    let mut k = 0;
                    while k < QE && i + k < w.n_in {
                        a[0] += w.weight(o, i + k) * x[i + k];
                        k += 1;
                    }
                    i += tpr * QE;
                }
                *slot = (a[0] + a[1]) + (a[2] + a[3]);
            }
            let mut step = tpr / 2;
            while step > 0 {
                for tid in 0..step {
                    partial[tid] += partial[tid + step];
                }
                step >>= 1;
            }
            partial[0]
        })
        .collect()
}
/// Literal model of `s_gemv_q8_split_kernel` (warp per row): lane `l` takes 16 consecutive elements at `l*16 + 512*k` into
/// sixteen accumulators; `acc = (((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))) + (((a8+a9)+(a10+a11))+((a12+a13)+(a14+a15)))`; lane 0
/// then reads the `__shfl_down_sync` tree with steps 16, 8, 4, 2, 1. `act` holds the dequantised activations (`d * q`).
pub fn q8_split_f32(w: &Weights, act: &[f32]) -> Vec<f32> {
    const QE: usize = 16;
    (0..w.n_out)
        .map(|o| {
            let mut lanes = [0.0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut a = [0.0f32; QE];
                let mut i = lane * QE;
                while i + QE <= w.n_in {
                    for k in 0..QE {
                        a[k] += w.weight(o, i + k) * act[i + k];
                    }
                    i += 32 * QE;
                }
                while i < w.n_in {
                    let mut k = 0;
                    while k < QE && i + k < w.n_in {
                        a[0] += w.weight(o, i + k) * act[i + k];
                        k += 1;
                    }
                    i += 32 * QE;
                }
                *slot = (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])))
                    + (((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15])));
            }
            for step in [16usize, 8, 4, 2, 1] {
                let old = lanes;
                for l in 0..32 {
                    if l + step < 32 {
                        lanes[l] = old[l] + old[l + step];
                    }
                }
            }
            lanes[0]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn golden() -> Value {
        serde_json::from_str(include_str!("../oracle/fixtures/s_gemv_legacy_golden.json")).unwrap()
    }
    fn u8s(v: &Value) -> Vec<u8> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect()
    }
    fn f32s(v: &Value) -> Vec<f32> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
    }
    fn form(c: &Value) -> SForm {
        SForm {
            code_bits: c["bits"].as_i64().unwrap() as i32,
            code_bias: c["bias"].as_i64().unwrap() as i32,
            group_elems: c["group"].as_i64().unwrap() as i32,
            codebook: if c["codebook"].as_i64().unwrap() == 1 { Codebook::Iq4Nl } else { Codebook::Affine },
            has_offset: c["has_offset"].as_i64().unwrap() == 1,
            act_kind: 0,
        }
    }
    fn bits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: model {x} vs shim-kernel {y}");
        }
    }

    #[test]
    fn golden_cases_match_the_shim_executed_kernels_bit_for_bit() {
        let g = golden();
        let mut checked = 0;
        for c in g["cases"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let f = form(c);
            let (n_in, n_out) = (c["n_in"].as_u64().unwrap() as usize, c["n_out"].as_u64().unwrap() as usize);
            let codes = u8s(&c["codes"]);
            let scales = f32s(&c["scales"]);
            let offset = if f.has_offset { Some(f32s(&c["offset"])) } else { None };
            let w = Weights { codes: &codes, scales: &scales, offset: offset.as_deref(), form: f, n_in, n_out };
            let exact = c["exact"].as_i64().unwrap() == 1;
            // fp16 activations
            let x: Vec<f32> = c["x"].as_array().unwrap().iter().map(|v| f16_to_f32(v.as_u64().unwrap() as u16)).collect();
            let y = f32s(&c["y_fp16"]);
            bits_eq(&split_f32(&w, &x, 64), &y, &format!("{name} split64"));
            if exact {
                // every order is exact: the naive kernel, the FP64 spec and the split kernel coincide
                bits_eq(&naive_f32(&w, &x), &y, &format!("{name} naive"));
                let r: Vec<f32> = reference_f64(&w, &x).iter().map(|&v| v as f32).collect();
                bits_eq(&r, &y, &format!("{name} f64"));
            }
            // Q8_K activations (4- and 8-bit forms with n_in % 256 == 0)
            let q8k = u8s(&c["q8k"]);
            if f.code_bits != 2 && !q8k.is_empty() {
                let a = q8k_dequant(&q8k, n_in);
                bits_eq(&q8_split_f32(&w, &a), &f32s(&c["y_q8k"]), &format!("{name} q8k split"));
            }
            // Q8_0 activations (the S2 entry is s2_gemv_q8, whose tree is the quad kernel's)
            let q80 = u8s(&c["q80"]);
            if !q80.is_empty() {
                let a = q8_0_dequant(&q80, n_in);
                let y80 = f32s(&c["y_q80"]);
                if f.code_bits != 2 {
                    bits_eq(&q8_split_f32(&w, &a), &y80, &format!("{name} q8_0 split"));
                } else {
                    assert!(exact);
                    let r: Vec<f32> = reference_f64(&w, &a).iter().map(|&v| v as f32).collect();
                    bits_eq(&r, &y80, &format!("{name} s2_gemv_q8"));
                }
            }
            checked += 1;
        }
        assert_eq!(checked, 8);
    }

    #[test]
    fn pack_unpack_roundtrip_all_widths() {
        for bits in [2u32, 4, 8] {
            let raw: Vec<u8> = (0..64u32).map(|i| ((i * 37 + 5) & ((1 << bits) - 1)) as u8).collect();
            let packed = pack_codes(&raw, bits);
            assert_eq!(packed.len(), 64 * bits as usize / 8);
            for (e, &r) in raw.iter().enumerate() {
                assert_eq!(code_at(&packed, bits, e), r as u32);
            }
        }
    }

    #[test]
    fn f16_conversion_covers_normal_subnormal_and_special() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn cuda_source_carries_the_codebook_and_every_entry() {
        let src = include_str!("s_gemv_legacy.cu");
        let table = IQ4NL.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
        let squashed: String = src.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(squashed.contains(&format!("kIq4Nl[16] = {{{table}}};")), "codebook drifted from s_gemv.cu");
        for b in [2, 4, 8] {
            assert!(src.contains(&format!("LELEKA_S_GEMV({b})")) && src.contains(&format!("LELEKA_S_GEMV_SPLIT({b})")));
        }
        for b in [4, 8] {
            assert!(src.contains(&format!("LELEKA_S_GEMV_Q8K({b})")));
        }
        for e in Kernel::ALL_ENTRIES {
            // macro-expanded entries are checked above through their invocations; the explicit ones by name
            let direct = src.contains(&format!("void {e}("));
            let via_macro = e.starts_with("leleka_s_gemv_") && !e.contains("q8k_split") && !e.contains("q8_0_split");
            let split = (e.contains("q8k_split") || e.contains("q8_0_split")) && src.contains(&format!("LELEKA_S_GEMV_Q8_SPLIT({e},"));
            assert!(direct || via_macro || split, "entry {e} not found in s_gemv_legacy.cu");
        }
        // the s2_gemv_fast code table was generated: row b is [(b>>2k & 3) - 1 for k in 0..4]
        assert!(src.contains("{-1.0f, -1.0f, -1.0f, -1.0f},"));
        assert!(src.contains("{2.0f, 2.0f, 2.0f, 2.0f}\n};"));
        assert!(src.contains("{0.0f, -1.0f, -1.0f, -1.0f},"));
    }

    #[test]
    fn entry_names_are_distinct_and_match_kernel_enum() {
        let mut all: Vec<&str> = Kernel::ALL_ENTRIES.to_vec();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 17);
        assert_eq!(Kernel::SGemv(8).entry(), "leleka_s_gemv_8");
        assert_eq!(Kernel::SGemvQ80Split(4).entry(), "leleka_s_gemv_q8_0_split_4");
        assert_eq!(Kernel::S2GemvFastUnstaged.entry(), "leleka_s2_gemv_fast_unstaged");
    }

    fn s4() -> SForm {
        SForm { code_bits: 4, code_bias: -8, group_elems: 32, codebook: Codebook::Affine, has_offset: false, act_kind: 0 }
    }

    #[test]
    fn plan_s_gemv_geometry_and_refusals() {
        let p = plan_s_gemv(2560, 10240, &s4(), false).unwrap().unwrap();
        assert_eq!(p.kernel, Kernel::SGemv(4));
        assert_eq!(p.launch, Launch { grid: [80, 1, 1], block: [128, 1, 1], dynamic_shared: 0 });
        assert_eq!(plan_s_gemv(0, 5, &s4(), false), Ok(None));
        assert_eq!(plan_s_gemv(2560, 0, &s4(), false), Ok(None));
        assert_eq!(plan_s_gemv(100, 8, &s4(), false), Err(Error::NInNotGroupMultiple { who: "s_gemv", n_in: 100, group: 32 }));
        let mut f = s4();
        f.has_offset = true;
        assert_eq!(plan_s_gemv(64, 8, &f, false), Err(Error::OffsetMissing { who: "s_gemv" }));
        assert!(plan_s_gemv(64, 8, &f, true).is_ok());
        f.code_bits = 3;
        assert_eq!(plan_s_gemv(64, 8, &f, true), Err(Error::UnsupportedCodeBits { who: "s_gemv", bits: 3 }));
        assert_eq!(Error::NInNotGroupMultiple { who: "s_gemv", n_in: 100, group: 32 }.message(), "s_gemv: n_in 100 is not a multiple of group_elems 32");
    }

    #[test]
    fn plan_split_uses_a_row_per_block_and_shift_group() {
        let f = SForm { code_bits: 2, code_bias: -1, group_elems: 64, ..SForm::default() };
        let p = plan_s_gemv_split(2560, 640, &f, 64, false).unwrap().unwrap();
        assert_eq!(p.kernel, Kernel::SGemvSplit(2));
        assert_eq!(p.group_shift, 6);
        assert_eq!(p.launch, Launch { grid: [640, 1, 1], block: [64, 1, 1], dynamic_shared: 256 });
        for t in [0, 3, 2048, -1] {
            assert_eq!(plan_s_gemv_split(2560, 640, &f, t, false), Err(Error::ThreadsPerRow { who: "s_gemv_split", threads: t }));
        }
        let odd = SForm { group_elems: 48, ..f };
        assert_eq!(plan_s_gemv_split(2560, 8, &odd, 32, false), Err(Error::GroupNotPowerOfTwo { who: "s_gemv_split", group: 48 }));
        let two = SForm { group_elems: 2, ..f };
        assert_eq!(plan_s_gemv_split(64, 8, &two, 32, false), Err(Error::GroupNotMultiple { who: "s_gemv_split", group: 2, multiple: 4 }));
        // stricter than the Original: n_in must be a group multiple
        assert!(plan_s_gemv_split(2562, 8, &f, 32, false).is_err());
    }

    #[test]
    fn plan_q8_kernels_enforce_the_activation_contract() {
        let f = SForm { code_bits: 4, code_bias: 0, group_elems: 32, codebook: Codebook::Iq4Nl, has_offset: false, act_kind: 1 };
        let p = plan_s_gemv_q8k_split(2560, 10240, &f).unwrap().unwrap();
        assert_eq!(p.launch, Launch { grid: [1280, 1, 1], block: [256, 1, 1], dynamic_shared: 0 });
        assert_eq!(p.group_shift, 5);
        assert_eq!(plan_s_gemv_q8k(2560, 10240, &f).unwrap().unwrap().launch.grid, [80, 1, 1]);
        // 640 is a multiple of 32 but not of 256: only the Q8_0 kernel serves ffn_down_shexp
        assert_eq!(plan_s_gemv_q8k_split(640, 2560, &f), Err(Error::NInNotBlockMultiple { who: "s_gemv_q8k_split", n_in: 640, block: 256 }));
        let p0 = plan_s_gemv_q8_0_split(640, 2560, &f).unwrap().unwrap();
        assert_eq!(p0.kernel, Kernel::SGemvQ80Split(4));
        assert_eq!(p0.launch.grid, [320, 1, 1]);
        assert_eq!(plan_s_gemv_q8_0_split(100, 8, &f), Err(Error::NInNotBlockMultiple { who: "s_gemv_q8_0_split", n_in: 100, block: 32 }));
        let g8 = SForm { group_elems: 8, ..f };
        assert_eq!(plan_s_gemv_q8_0_split(640, 8, &g8), Err(Error::GroupNotMultiple { who: "s_gemv_q8_0_split", group: 8, multiple: 16 }));
        let s2 = SForm { code_bits: 2, ..f };
        assert!(matches!(plan_s_gemv_q8k(256, 8, &s2), Err(Error::NoActivationContract { bits: 2, .. })));
        assert!(matches!(plan_s_gemv_q8k_split(256, 8, &s2), Err(Error::NoActivationContract { bits: 2, .. })));
        assert!(matches!(plan_s_gemv_q8_0_split(256, 8, &s2), Err(Error::NoActivationContract { bits: 2, .. })));
    }

    #[test]
    fn plan_s2_kernels() {
        assert_eq!(plan_s2_gemv(2560, 300).unwrap().unwrap().launch, Launch { grid: [3, 1, 1], block: [128, 1, 1], dynamic_shared: 0 });
        assert!(plan_s2_gemv(100, 8).is_err());
        let q = plan_s2_gemv_quads(2560, 640, 32).unwrap().unwrap();
        assert_eq!(q.launch, Launch { grid: [640, 1, 1], block: [32, 1, 1], dynamic_shared: 128 });
        assert_eq!(plan_s2_gemv_quads(6, 8, 32), Err(Error::NInNotBlockMultiple { who: "s2_gemv_quads", n_in: 6, block: 4 }));
        assert!(plan_s2_gemv_quads(64, 8, 24).is_err());
        assert_eq!(plan_s2_gemv_q8(640, 8, 64).unwrap().unwrap().launch.dynamic_shared, 256);
        assert!(plan_s2_gemv_q8(96, 8, 64).is_err());
        let st = plan_s2_gemv_fast(2560, 640, 64, true).unwrap().unwrap();
        assert_eq!(st.kernel, Kernel::S2GemvFastStaged);
        assert_eq!(st.launch.dynamic_shared, 8192 + 256);
        let un = plan_s2_gemv_fast(2560, 640, 64, false).unwrap().unwrap();
        assert_eq!((un.kernel, un.launch.dynamic_shared), (Kernel::S2GemvFastUnstaged, 256));
        assert_eq!(plan_s2_gemv_fast(8192, 8, 64, true), Err(Error::StagingLimit { n_in: 8192 }));
        assert!(plan_s2_gemv_fast(8192, 8, 64, false).is_ok());
    }

    #[test]
    fn grid_overflow_is_refused_not_truncated() {
        let f = SForm { code_bits: 2, ..SForm::default() };
        let big = (u32::MAX as i64) + 1;
        assert!(matches!(plan_s_gemv_split(64, big, &f, 32, false), Err(Error::GridTooLarge { .. })));
    }
}
