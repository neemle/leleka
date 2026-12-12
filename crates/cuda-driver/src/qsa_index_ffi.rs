//! Private fixed Original QSA entries. No stream/Blas ownership or public grid API.
use crate::{Error, Result, combine, ffi::BufferHandle};
use leleka_cuda_model::serving_context::ServingContext;
use std::ffi::CStr;
pub(crate) enum Arg {
    Address(BufferHandle),
    I32(i32),
    I64(i64),
    U32(u32),
    F32(f32),
}
enum Value {
    Address(u64),
    I32(i32),
    I64(i64),
    U32(u32),
    F32(f32),
}
pub(crate) struct Arguments {
    values: Box<[Value]>,
    pointers: Vec<*mut std::ffi::c_void>,
}
impl Arguments {
    /// The arguments of `shape` followed, where its kernel takes them, by the serving context's RoPE constants.
    pub(crate) fn for_launch(serving: &ServingContext, shape: Launch, mut values: Vec<Arg>) -> Result<Self> {
        shape.check_reach(serving)?;
        if shape.carries_rope() {
            values.extend(rope_tail(rope_abi()?, serving.rope_is_scaled(), serving.rope_args)?);
        }
        Self::new(values)
    }
    pub(crate) fn new(values: Vec<Arg>) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(values.len()).map_err(|_| Error::HostAllocation)?;
        let mut stored = Vec::new();
        stored.try_reserve_exact(values.len()).map_err(|_| Error::HostAllocation)?;
        stored.extend(values.into_iter().map(|a| match a {
            Arg::Address(h) => Value::Address(h.qwen_address()),
            Arg::I32(v) => Value::I32(v),
            Arg::I64(v) => Value::I64(v),
            Arg::U32(v) => Value::U32(v),
            Arg::F32(v) => Value::F32(v),
        }));
        Ok(Self { values: stored.into_boxed_slice(), pointers })
    }
}
// ---- ROPE-ARGS ABI 1 -------------------------------------------------------------------------------------
// The five rotating-index kernels used to bake the identity RoPE (`freq_scale=1, corr=0, ext=0, mscale=1`). The
// `.cu` sources now take those as five trailing arguments, but the committed PTX is built separately (on the Linux
// host, pinned toolkit): until it is regenerated its entries still have the old parameter lists. The embedded PTX
// is therefore inspected once and the launch arguments follow whatever it declares; a scaled RoPE against the
// frozen PTX, or a half-regenerated asset set, is refused before any launch.
const INDEX_PTX: &str = include_str!("qsa_prompt_indexer.ptx");
const POSTOPS_PTX: &str = include_str!("qsa_prompt_postops.ptx");
const DECODE_POSTOPS_PTX: &str = include_str!("qsa_decode_postops.ptx");
/// (PTX, entry, frozen parameter count) of every ROPE-ARGS entry; five parameters are appended.
const ROPE_ENTRIES: [(&str, &str, usize); 5] = [
    (INDEX_PTX, "qsa_append_first", 6),
    (INDEX_PTX, "qsa_append_blocks", 13),
    (INDEX_PTX, "qsa_decode_append", 11),
    (POSTOPS_PTX, "qsa_rope_rows", 6),
    (DECODE_POSTOPS_PTX, "qsa_decode_rope", 6),
];
pub(crate) const ROPE_ARGS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RopeAbi {
    /// The committed PTX: no scaling arguments, identity RoPE only.
    Frozen,
    /// Regenerated PTX: five trailing scaling arguments on every ROPE-ARGS entry.
    Extended,
}

/// Classify the embedded PTX set. `Err` for a mixed or unrecognised set.
pub(crate) fn rope_abi_of(entries: &[(&str, &str, usize)]) -> Result<RopeAbi> {
    use leleka_context::ptx_abi::{SetAbi, classify_set};
    match classify_set(entries, ROPE_ARGS) {
        Some(SetAbi::Frozen) => Ok(RopeAbi::Frozen),
        Some(SetAbi::Extended) => Ok(RopeAbi::Extended),
        None => Err(Error::UnsupportedQwenOperation),
    }
}

pub(crate) fn rope_abi() -> Result<RopeAbi> {
    static ABI: std::sync::OnceLock<Result<RopeAbi>> = std::sync::OnceLock::new();
    ABI.get_or_init(|| rope_abi_of(&ROPE_ENTRIES)).clone()
}

/// The trailing arguments for `abi` and the configured serving RoPE, or the refusal.
pub(crate) fn rope_tail(
    abi: RopeAbi,
    scaled: bool,
    r: leleka_context::rope_scaling::RopeKernelArgs,
) -> Result<Vec<Arg>> {
    match (abi, scaled) {
        (RopeAbi::Frozen, false) => Ok(Vec::new()),
        (RopeAbi::Frozen, true) => Err(Error::UnsupportedQwenOperation),
        (RopeAbi::Extended, _) => Ok(vec![
            Arg::F32(r.freq_scale),
            Arg::F32(r.corr_low),
            Arg::F32(r.corr_high),
            Arg::F32(r.ext_factor),
            Arg::F32(r.attn_factor),
        ]),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Entry {
    First,
    Blocks,
    Tail,
    Rms,
    Rope,
    Split,
    Scan,
    ScoreScan,
    Round,
    Tc,
    ScoreTail,
    Topk,
    DecodeAppend,
    DecodeScores,
    DecodeRms,
    DecodeRope,
}
impl Entry {
    fn name(self) -> &'static CStr {
        match self {
            Self::First => c"qsa_append_first",
            Self::Blocks => c"qsa_append_blocks",
            Self::Tail => c"qsa_append_tail",
            Self::Rms => c"qsa_rms_rows",
            Self::Rope => c"qsa_rope_rows",
            Self::Split => c"qsa_split_q",
            Self::Round => c"qsa_round_index_rows",
            Self::Scan => c"qsa_index_scan",
            other => other.late_name(),
        }
    }
    /// `name` of the entries after `Scan`.
    fn late_name(self) -> &'static CStr {
        match self {
            Self::ScoreScan => c"qsa_score_scan",
            Self::Tc => c"qsa_score_tc",
            Self::ScoreTail => c"qsa_score_tail",
            Self::Topk => c"qsa_topk_ref",
            Self::DecodeAppend => c"qsa_decode_append",
            Self::DecodeScores => c"qsa_decode_scores",
            Self::DecodeRms => c"qsa_decode_rms",
            Self::DecodeRope => c"qsa_decode_rope",
            Self::First
            | Self::Blocks
            | Self::Tail
            | Self::Rms
            | Self::Rope
            | Self::Split
            | Self::Round
            | Self::Scan => unreachable!("named by Entry::name"),
        }
    }
    fn index(self) -> usize {
        self as usize
    }
}
#[derive(Clone, Copy)]
pub(crate) enum Launch {
    First,
    Blocks(u32),
    Tail,
    Rms(u32),
    Rope(u32),
    Split(u32),
    Scan(u32),
    ScoreScan(u32),
    Round(u32),
    Tc { t: u32, reach: u32 },
    ScoreTail(u32),
    Topk(u32),
    DecodeAppend,
    DecodeScores,
    DecodeRms(u32),
    DecodeRope(u32),
}
/// A decode norm/rope runs over the 2 key heads, the 4 index heads or the query heads of one of the kernel sets.
fn decode_widths_allowed(heads: u32) -> bool {
    [2usize, 4].contains(&(heads as usize))
        || leleka_model_profile::KERNEL_SETS.iter().any(|set| set.geometry.dims().heads == heads as usize)
}
impl Launch {
    /// The launches whose kernels carry the ROPE-ARGS trailing arguments.
    fn carries_rope(self) -> bool {
        matches!(self, Self::First | Self::Blocks(_) | Self::Rope(_) | Self::DecodeAppend | Self::DecodeRope(_))
    }
    /// Refuses a ScoreTC reach past the score row of the serving context (checked where the arguments are built, which
    /// is where the serving context is known).
    fn check_reach(self, serving: &ServingContext) -> Result<()> {
        match self {
            Self::Tc { reach, .. } if reach as usize > serving.geometry.max_blocks() => Err(Error::InvalidQwenShape),
            _ => Ok(()),
        }
    }
    /// Refuses the launches whose extents the Original fixes: the ScoreTC window and the decode norm/rope widths.
    fn check_extents(self) -> Result<()> {
        match self {
            Self::Tc { t, reach } => {
                if !(1..=256).contains(&t) || reach == 0 {
                    return Err(Error::InvalidQwenShape);
                }
            }
            // the key (2) and index (4) heads, and the query heads of a kernel set
            Self::DecodeRms(n) | Self::DecodeRope(n) if !decode_widths_allowed(n) => {
                return Err(Error::InvalidQwenShape);
            }
            _ => {}
        }
        Ok(())
    }
    fn shape(self) -> Result<(Entry, u32, u32, u32, u32)> {
        self.check_extents()?;
        let (entry, x, y, threads, shared) = self.raw_shape();
        if x == 0 || y == 0 {
            return Err(Error::InvalidQwenShape);
        }
        Ok((entry, x, y, threads, shared))
    }
    /// `(entry, grid x, grid y, threads, dynamic shared bytes)` before the empty-grid check.
    fn raw_shape(self) -> (Entry, u32, u32, u32, u32) {
        match self {
            Self::First => (Entry::First, 1, 1, 256, 0),
            Self::Blocks(n) => (Entry::Blocks, n, 1, 256, 0),
            Self::Tail => (Entry::Tail, 3, 1, 128, 0),
            Self::Rms(n) => (Entry::Rms, n, 1, 256, 0),
            Self::Rope(n) => (Entry::Rope, n, 1, 32, 0),
            Self::Split(n) => (Entry::Split, n.div_ceil(256), 1, 256, 0),
            Self::Round(n) => (Entry::Round, n.div_ceil(256), 1, 256, 0),
            Self::Scan(n) => (Entry::Scan, n.div_ceil(256), 1, 256, 0),
            other => other.late_raw_shape(),
        }
    }
    /// `raw_shape` of the launches after `Scan`.
    fn late_raw_shape(self) -> (Entry, u32, u32, u32, u32) {
        match self {
            Self::ScoreScan(n) => (Entry::ScoreScan, n.div_ceil(256), 1, 256, 0),
            Self::Tc { t, reach } => (Entry::Tc, reach.div_ceil(128), t.div_ceil(16), 128, 49920),
            Self::ScoreTail(t) => (Entry::ScoreTail, t, 1, 32, 0),
            Self::Topk(t) => (Entry::Topk, t, 1, 256, 0),
            Self::DecodeRms(n) => (Entry::DecodeRms, n, 1, 256, 0),
            Self::DecodeRope(n) => (Entry::DecodeRope, 1, n, 128, 0),
            Self::DecodeAppend => (Entry::DecodeAppend, 1, 1, 256, 0),
            Self::DecodeScores => (Entry::DecodeScores, 256, 1, 256, 0),
            Self::First
            | Self::Blocks(_)
            | Self::Tail
            | Self::Rms(_)
            | Self::Rope(_)
            | Self::Split(_)
            | Self::Round(_)
            | Self::Scan(_) => unreachable!("shaped by Launch::raw_shape"),
        }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod driver_backed;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use driver_backed::{Module, theta};
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Module {
    pub(crate) fn load(_: &'static [u8], _: &'static [u8], _: &'static [u8], _: &'static [u8]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: Launch, _: usize, _: &mut Arguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) fn theta() -> f32 {
    0.0
} // unsupported platform refuses before any producer.
