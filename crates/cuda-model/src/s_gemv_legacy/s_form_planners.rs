//! Launch planners of the S-form GEMV kernels (plain, split, q8_K and q8_0 variants), their entry names
//! (`Kernel::entry`) and the `Default` of `SForm`.
//! Apart from `s2_gemv_planners`, which plans the S2 family.

use super::{
    Codebook, Error, Kernel, Launch, Plan, Q8_0_BLOCK_ELEMS, Q8K_BLOCK_ELEMS, S2_FAST_MAX_SHARED_HALVES, S2_QK, SForm,
};

impl Default for SForm {
    fn default() -> Self {
        Self {
            code_bits: 2,
            code_bias: -1,
            group_elems: 64,
            codebook: Codebook::Affine,
            has_offset: false,
            act_kind: 0,
        }
    }
}
impl Kernel {
    /// Export name in `s_gemv_legacy.cu` / its PTX.
    pub fn entry(self) -> &'static str {
        match self {
            Self::SGemv(bits) => sgemv_entry(bits),
            Self::SGemvSplit(bits) => sgemv_split_entry(bits),
            Self::SGemvQ8k(bits) => sgemv_q8k_entry(bits),
            Self::SGemvQ8kSplit(bits) => sgemv_q8k_split_entry(bits),
            Self::SGemvQ80Split(bits) => sgemv_q8_0_split_entry(bits),
            Self::S2Gemv => "leleka_s2_gemv",
            Self::S2GemvQuads => "leleka_s2_gemv_quads",
            Self::S2GemvQ8 => "leleka_s2_gemv_q8",
            Self::S2GemvFastStaged => "leleka_s2_gemv_fast_staged",
            Self::S2GemvFastUnstaged => "leleka_s2_gemv_fast_unstaged",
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
fn sgemv_entry(bits: u8) -> &'static str {
    match bits {
        2 => "leleka_s_gemv_2",
        4 => "leleka_s_gemv_4",
        8 => "leleka_s_gemv_8",
        _ => unreachable!("planners only construct widths the entry table has"),
    }
}
fn sgemv_split_entry(bits: u8) -> &'static str {
    match bits {
        2 => "leleka_s_gemv_split_2",
        4 => "leleka_s_gemv_split_4",
        8 => "leleka_s_gemv_split_8",
        _ => unreachable!("planners only construct widths the entry table has"),
    }
}
fn sgemv_q8k_entry(bits: u8) -> &'static str {
    match bits {
        4 => "leleka_s_gemv_q8k_4",
        8 => "leleka_s_gemv_q8k_8",
        _ => unreachable!("planners only construct widths the entry table has"),
    }
}
fn sgemv_q8k_split_entry(bits: u8) -> &'static str {
    match bits {
        4 => "leleka_s_gemv_q8k_split_4",
        8 => "leleka_s_gemv_q8k_split_8",
        _ => unreachable!("planners only construct widths the entry table has"),
    }
}
fn sgemv_q8_0_split_entry(bits: u8) -> &'static str {
    match bits {
        4 => "leleka_s_gemv_q8_0_split_4",
        8 => "leleka_s_gemv_q8_0_split_8",
        _ => unreachable!("planners only construct widths the entry table has"),
    }
}
impl Error {
    pub fn message(&self) -> String {
        match self {
            Self::NInNotGroupMultiple { who, n_in, group } => {
                format!("{who}: n_in {n_in} is not a multiple of group_elems {group}")
            }
            Self::OffsetMissing { who } => format!("{who}: form says has_offset but offset is null"),
            Self::UnsupportedCodeBits { who, bits } => format!("{who}: unsupported code_bits {bits}"),
            Self::NoActivationContract { who, bits } => {
                format!("{who}: code_bits {bits} has no activation contract for this kernel")
            }
            Self::NInNotBlockMultiple { who, n_in, block } => {
                format!("{who}: n_in {n_in} is not a multiple of {block}")
            }
            Self::GroupNotPowerOfTwo { who, group } => {
                format!("{who}: group_elems must be a power of two, got {group}")
            }
            Self::GroupNotMultiple { who, group, multiple } => {
                format!("{who}: group_elems {group} is not a multiple of {multiple}")
            }
            Self::ThreadsPerRow { who, threads } => {
                format!("{who}: threads_per_row must be a power of two in 1..1024, got {threads}")
            }
            Self::StagingLimit { n_in } => {
                format!("s2_gemv_fast: n_in {n_in} exceeds the {S2_FAST_MAX_SHARED_HALVES}-half shared staging limit")
            }
            Self::GridTooLarge { who, n_out } => format!("{who}: n_out {n_out} does not fit a CUDA grid dimension"),
        }
    }
}

pub(super) fn grid_for(who: &'static str, blocks: i64) -> Result<u32, Error> {
    u32::try_from(blocks).map_err(|_| Error::GridTooLarge { who, n_out: blocks })
}
pub(super) fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}
pub(super) fn group_shift_of(group: i32) -> i32 {
    let mut s = 0;
    while (1i32 << s) < group {
        s += 1;
    }
    s
}
pub(super) fn check_tpr(who: &'static str, tpr: i32) -> Result<(), Error> {
    if !(1..=1024).contains(&tpr) || (tpr & (tpr - 1)) != 0 {
        Err(Error::ThreadsPerRow { who, threads: tpr })
    } else {
        Ok(())
    }
}
pub(super) fn bits_u8(who: &'static str, bits: i32, allowed: &[i32], contract: bool) -> Result<u8, Error> {
    if allowed.contains(&bits) {
        Ok(bits as u8)
    } else if contract {
        Err(Error::NoActivationContract { who, bits })
    } else {
        Err(Error::UnsupportedCodeBits { who, bits })
    }
}

/// `s_gemv`: one thread per output row, 128 threads, `ceil(n_out / 128)` blocks. `offset_present` is `offset !=
/// nullptr`.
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
    Ok(Some(Plan {
        kernel: Kernel::SGemv(bits),
        launch: Launch { grid: [grid, 1, 1], block: [128, 1, 1], dynamic_shared: 0 },
        group_shift: 0,
    }))
}

/// The thread count, the group size and the offset of a split `s_gemv` launch must fit.
fn split_checks(
    who: &'static str,
    n_in: i64,
    form: &SForm,
    (threads_per_row, offset_present): (i32, bool),
) -> Result<(), Error> {
    check_tpr(who, threads_per_row)?;
    if form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0 {
        return Err(Error::GroupNotPowerOfTwo { who, group: form.group_elems });
    }
    if form.group_elems % 4 != 0 {
        return Err(Error::GroupNotMultiple { who, group: form.group_elems, multiple: 4 });
    }
    if n_in % form.group_elems as i64 != 0 {
        return Err(Error::NInNotGroupMultiple { who, n_in, group: form.group_elems });
    }
    if form.has_offset && !offset_present {
        return Err(Error::OffsetMissing { who });
    }
    Ok(())
}
/// `s_gemv_split` / `s_gemv_split_async`: one block of `threads_per_row` threads per row, `threads_per_row * 4` bytes
/// of dynamic shared memory for the reduction tree.
pub fn plan_s_gemv_split(
    n_in: i64,
    n_out: i64,
    form: &SForm,
    threads_per_row: i32,
    offset_present: bool,
) -> Result<Option<Plan>, Error> {
    const WHO: &str = "s_gemv_split";
    if n_in <= 0 || n_out <= 0 {
        return Ok(None);
    }
    split_checks(WHO, n_in, form, (threads_per_row, offset_present))?;
    let bits = bits_u8(WHO, form.code_bits, &[2, 4, 8], false)?;
    let grid = grid_for(WHO, n_out)?;
    Ok(Some(Plan {
        kernel: Kernel::SGemvSplit(bits),
        launch: Launch {
            grid: [grid, 1, 1],
            block: [threads_per_row as u32, 1, 1],
            dynamic_shared: threads_per_row as u32 * 4,
        },
        group_shift: group_shift_of(form.group_elems),
    }))
}

pub(super) fn q8_form_ok(who: &'static str, form: &SForm, n_in: i64) -> Result<(), Error> {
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
    Ok(Some(Plan {
        kernel: Kernel::SGemvQ8k(bits),
        launch: Launch { grid: [grid, 1, 1], block: [128, 1, 1], dynamic_shared: 0 },
        group_shift: 0,
    }))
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
    Ok(Some(Plan {
        kernel: Kernel::SGemvQ8kSplit(bits),
        launch: Launch { grid: [grid, 1, 1], block: [256, 1, 1], dynamic_shared: 0 },
        group_shift: shift,
    }))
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
    Ok(Some(Plan {
        kernel: Kernel::S2Gemv,
        launch: Launch { grid: [grid, 1, 1], block: [128, 1, 1], dynamic_shared: 0 },
        group_shift: 0,
    }))
}
