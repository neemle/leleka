//! claude/s11-s9-combine-headmix: two kernel-count switches of the verify window's FFN end and graph tail.
//! Both are off by default, independent, and compute
//! every output word with the operations of the launches they replace, in the same order.
//!
//! * `LELEKA_SM120_COMBINE_VEC4` (step S11): the routed-expert combine as upstream's `combine_k10_vec4`
//!   (`sm120_combine_vec4.cu`, one thread a column quartet, float4 loads and stores) instead of `mtp_full_combine`
//!   (one thread a column). One launch a layer either way; k = 10, `n_embd % 4 == 0` and 16-byte aligned rows or the
//!   scalar launch stays.
//! * `LELEKA_SM120_HEAD_MIX_MULTI` (step S9): the final mixer of the window's tokens as one `fused_gr_read_multi`
//!   call (3 launches) instead of five launches per token. Pure planning over kernels the layers already load
//!   (`original_verify_window_gr/plan_head_mix_multi.rs`); no asset of its own.
// `ptx` below is read from `../sm120_combine_vec4.ptx` (this file lives one directory below the sealed assets)
use super::kernels::{A, ArenaMap, AssetSpec, Launch, LaunchExtent};
use super::layout::OriginalVerifyGeometry;
use super::sm120::Sm120Switches;
use super::window_record::Rows;
use crate::{Error, Result};

pub(crate) const E_COMBINE_VEC4: &str = "leleka_verify_combine_k10_vec4";
/// The routed experts per token the loaded image is compiled for (`LK_N_EXPERT_USED`: 10 in the sealed Flash-Next
/// image, 8 in the q4_lite one); the entry keeps its Flash-Next name.
fn routed_experts() -> usize {
    crate::arch_ptx::active_kernel_set().geometry.experts_used as usize
}
/// Column quartets a block covers (`__launch_bounds__(128)` of the kernel).
const QUARTETS_PER_BLOCK: usize = 128;
const VECTOR_ALIGN: u64 = 16;

/// `sm120_combine_vec4.cu` (nvcc 13.2.86, `--fmad=true --ftz=false`); plan entry in
/// `scripts/gpu-bringup/extra-seal-plan.json` (group `sm120-decode`).
pub(crate) static COMBINE_VEC4: AssetSpec = AssetSpec {
    name: "sm120_combine_vec4.ptx",
    ptx: concat!(include_str!("../sm120_combine_vec4.ptx"), "\0").as_bytes(),
    sha: [
        11, 118, 103, 100, 100, 251, 45, 239, 83, 193, 186, 163, 167, 9, 251, 154, 241, 101, 148, 174, 235, 40, 95, 57,
        157, 6, 224, 156, 91, 69, 120, 162,
    ],
    entries: &[E_COMBINE_VEC4],
    unsealed: "Original verifier asset unsealed: sm120_combine_vec4.ptx (COMBINE_VEC4 float4 routed-expert combine)",
};

/// The resolved switches of one window recording.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CombineHeadKernels {
    pub combine_vec4: bool,
    pub head_mix_multi: bool,
}
impl CombineHeadKernels {
    pub(crate) fn from_switches(s: &Sm120Switches) -> Self {
        Self { combine_vec4: s.combine_vec4, head_mix_multi: s.head_mix_multi }
    }
    /// The asset the window preloads before capture (none when `COMBINE_VEC4` is off).
    pub(crate) fn assets(self) -> Vec<&'static AssetSpec> {
        if self.combine_vec4 { vec![&COMBINE_VEC4] } else { Vec::new() }
    }
}

/// Resolves the switches for the card and loads the asset before capture (module loading is not capturable). A
/// requested switch whose asset is not sealed refuses the recording, so a paired A/B never runs the default path under
/// the name of the switch.
pub(crate) fn prepare(journal: &super::OriginalVerifyGdnJournal<'_>) -> Result<CombineHeadKernels> {
    let major = journal.window_device_attribute(super::gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = journal.window_device_attribute(super::gr::ATTR_COMPUTE_CAPABILITY_MINOR)?;
    let kernels = CombineHeadKernels::from_switches(&Sm120Switches::from_env(major, minor));
    journal.ensure_window_assets(&kernels.assets())?;
    if kernels != CombineHeadKernels::default() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!("leleka-serve combine/head-mix kernels: {kernels:?} (compute capability {major}.{minor})")
        });
    }
    Ok(kernels)
}

/// What the vector combine needs from the window: the geometry, whether the Original's native combine is the scalar
/// path being replaced (`MoeKnobs::native_combine`), the recorder's `batched` flag, and the arena buffer the routed
/// products are read from (`parts`, or `hit_out` when every expert of the window is resident).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CombineSite {
    pub rows: Rows,
    pub batched: bool,
    pub native_combine: bool,
    pub source: &'static str,
}

/// The launches of `plan_combine` as `leleka_verify_combine_k10_vec4`: ONE launch over all rows of the group when
/// `batched` (grid.y = token), else one per row. `None` when the shape or an address does not fit the vector kernel;
/// the caller then plans the scalar launches, which compute the same words.
pub(crate) fn plan_combine_vec4(
    arena: &(impl ArenaMap + ?Sized),
    g: &OriginalVerifyGeometry,
    site: CombineSite,
) -> Result<Option<Vec<Launch>>> {
    let rows = site.rows;
    check_rows(g, site)?;
    if !site.native_combine || g.k != routed_experts() || !g.n.is_multiple_of(4) {
        return Ok(None);
    }
    let groups: Vec<(usize, usize)> =
        if site.batched { vec![(rows.begin, rows.len())] } else { (rows.begin..rows.end).map(|t| (t, 1)).collect() };
    let mut launches = Vec::with_capacity(groups.len());
    for (first, tokens) in groups {
        match combine_launch(arena, g, site.source, (first, tokens))? {
            Some(launch) => launches.push(launch),
            None => return Ok(None),
        }
    }
    Ok(Some(launches))
}

/// The rows the scalar planner accepts: a non-empty range inside the window, one of two groups, two rows when batched.
fn check_rows(g: &OriginalVerifyGeometry, site: CombineSite) -> Result<()> {
    let rows = site.rows;
    if rows.begin >= rows.end || rows.end > g.max_t || rows.group > 1 || (site.batched && rows.len() < 2) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

/// One launch over `tokens` rows from row `first`; `None` when a row base is not 16-byte aligned.
fn combine_launch(
    arena: &(impl ArenaMap + ?Sized),
    g: &OriginalVerifyGeometry,
    source: &str,
    (first, tokens): (usize, usize),
) -> Result<Option<Launch>> {
    let (n, k) = (g.n, g.k);
    let floats = |name: &str, per_token: usize| arena.span(name, first * per_token * 4, tokens * per_token * 4);
    let (parts, weights, shared, out) =
        (floats(source, k * n)?, floats("w", k)?, floats("shared", n)?, floats("bo", n)?);
    if [parts, shared, out].iter().any(|a| a % VECTOR_ALIGN != 0) {
        return Ok(None);
    }
    let n4 = n / 4;
    let extent = LaunchExtent::new(
        [n4.div_ceil(QUARTETS_PER_BLOCK) as u32, tokens as u32, 1],
        [QUARTETS_PER_BLOCK as u32, 1, 1],
        0,
    );
    let args = vec![A::P(parts), A::P(weights), A::P(shared), A::P(out), A::I64(n4 as i64)];
    Launch::new(&COMBINE_VEC4, E_COMBINE_VEC4, extent, args).map(Some)
}

#[cfg(test)]
#[path = "original_verify_window_combine_head/tests.rs"]
mod tests;
