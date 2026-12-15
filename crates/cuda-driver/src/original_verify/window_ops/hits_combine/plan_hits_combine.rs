//! The sealed asset and the planner of D2 `LELEKA_SM120_HITS_IN_COMBINE` (`sm120_combine_hits.cu`).
//!
//! One launch replaces `moe_hit_add` (`add_hits_kernel`, 48 per graph) and the combine (`mtp_full_combine` or
//! `leleka_verify_combine_k10_vec4`) of a layer. It is planned for ALL rows of the group in one launch whether the
//! recorder calls the combine batched or per row: every token is an independent block row (`grid.y`), the hit list is
//! relative to the group's first row exactly as in `plan_hit_add` (whose launch takes `parts` and `hit_out` at the
//! group's first row), and the arithmetic per element does not depend on the grouping.
use crate::original_verify::OriginalVerifyGeometry;
use crate::original_verify::kernels::{A, ArenaMap, AssetSpec, Launch, LaunchExtent};
use crate::original_verify::window_record::Rows;
use crate::{Error, Result};

pub(crate) const E_COMBINE_HITS: &str = "leleka_verify_combine_k10_vec4_hits";
/// The routed experts per token the kernel is written for (Qwen3.5-122B-A10B: top-10).
const ROUTED_EXPERTS: usize = 10;
/// Column quartets a block covers (`__launch_bounds__(128)` of the kernel).
const QUARTETS_PER_BLOCK: usize = 128;
const VECTOR_ALIGN: u64 = 16;

/// `sm120_combine_hits.cu` (nvcc 13.2.86, `--fmad=true --ftz=false`); plan entry in
/// `scripts/gpu-bringup/extra-seal-plan.json` (group `sm120-decode`).
pub(crate) static HITS_COMBINE: AssetSpec = AssetSpec {
    name: "sm120_combine_hits.ptx",
    ptx: concat!(include_str!("../../../sm120_combine_hits.ptx"), "\0").as_bytes(),
    sha: [
        167, 221, 5, 153, 20, 187, 51, 255, 103, 227, 166, 6, 169, 179, 141, 180, 228, 225, 133, 121, 209, 86, 86, 50,
        6, 143, 132, 170, 183, 52, 112, 247,
    ],
    entries: &[E_COMBINE_HITS],
    unsealed: "Original verifier asset unsealed: sm120_combine_hits.ptx (HITS_IN_COMBINE folded combine)",
};

/// What the folded combine needs from the window: the rows, whether the Original's native combine is the one being
/// replaced (`MoeKnobs::native_combine`; the legacy combine is double precision), and the addresses of the group's hit
/// list (`PlanLayout::dst`) and hit count (`PlanLayout::counts + 1`) words.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HitsCombineSite {
    pub rows: Rows,
    pub native_combine: bool,
    pub hit_rows: u64,
    pub hit_count: u64,
}

/// The device addresses of the five spans of the rows the kernel reads and writes.
struct Spans {
    parts: u64,
    hits: u64,
    weights: u64,
    shared: u64,
    out: u64,
}
impl Spans {
    /// The spans of `rows` (a contiguous run of tokens from `rows.begin`).
    fn of(arena: &(impl ArenaMap + ?Sized), g: &OriginalVerifyGeometry, rows: Rows) -> Result<Self> {
        let (n, k, tokens) = (g.n, g.k, rows.len());
        let floats = |name: &str, per: usize| arena.span(name, rows.begin * per * 4, tokens * per * 4);
        Ok(Self {
            parts: floats("parts", k * n)?,
            hits: floats("hit_out", k * n)?,
            weights: floats("w", k)?,
            shared: floats("shared", n)?,
            out: floats("bo", n)?,
        })
    }
    /// The float4 loads and the store need 16-byte aligned parts, hit, shared and output rows.
    fn vector_aligned(&self) -> bool {
        [self.parts, self.hits, self.shared, self.out].iter().all(|a| a % VECTOR_ALIGN == 0)
    }
    /// The kernel arguments in declaration order.
    fn args(&self, site: HitsCombineSite, n4: usize) -> Vec<A> {
        let (hit_rows, hit_count) = (site.hit_rows, site.hit_count);
        let spans = [self.parts, self.hits, hit_rows, hit_count, self.weights, self.shared, self.out];
        spans.into_iter().map(A::P).chain([A::I64(n4 as i64)]).collect()
    }
}

/// The launch of `leleka_verify_combine_k10_vec4_hits` over `site.rows`; `None` when the shape or an address does not
/// fit the kernel and the caller keeps `add_hits` + the scalar combine, which compute the same words.
pub(crate) fn plan_hits_combine(
    arena: &(impl ArenaMap + ?Sized),
    g: &OriginalVerifyGeometry,
    site: HitsCombineSite,
) -> Result<Option<Launch>> {
    let rows = site.rows;
    if rows.begin >= rows.end || rows.end > g.max_t || rows.group > 1 {
        return Err(Error::InvalidQwenShape);
    }
    if !site.native_combine || g.k != ROUTED_EXPERTS || !g.n.is_multiple_of(4) {
        return Ok(None);
    }
    let spans = Spans::of(arena, g, rows)?;
    if !spans.vector_aligned() {
        return Ok(None);
    }
    let n4 = g.n / 4;
    let grid = [n4.div_ceil(QUARTETS_PER_BLOCK) as u32, rows.len() as u32, 1];
    let extent = LaunchExtent::new(grid, [QUARTETS_PER_BLOCK as u32, 1, 1], 0);
    Launch::new(&HITS_COMBINE, E_COMBINE_HITS, extent, spans.args(site, n4)).map(Some)
}
