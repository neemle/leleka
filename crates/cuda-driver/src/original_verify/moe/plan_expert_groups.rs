//! Planner of the routed-expert launches of a window group: gate/up, SwiGLU with q8_1 quantization and down projection
//! per tier, then the hit add and the MoE combine (batched, native per row, or legacy).

use super::super::down;
use super::{
    A, ArenaMap, COMBINE, E_ADD_HITS, E_COMBINE, E_MOE_COMBINE, E_QUANTIZE_Q8_1, E_SWIGLU_ENTRIES, Error, ExpertBlob,
    ExpertTier, HEAD_IQ_EXPERT, Launch, LaunchExtent, MoeKnobs, OriginalVerifyExpertFormats, OriginalVerifyGeometry,
    PlanLayout, Result, Rows, S2_HITS, SHARED, check_rows, expert_scratch, f32s, plan_word, proj, trellis_experts,
};

/// The row arena the planners read, as a trait object (one place names the dyn).
type Arena<'a> = &'a dyn ArenaMap;

/// The routed experts one tier computes for a group: the layer, the group's rows and the tier.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpertGroupSite {
    pub layer: usize,
    pub rows: Rows,
    pub tier: ExpertTier,
    /// D1 `DOWN_SUB16` (`WindowPolicy::ffn`): plan the down projection with the group-strided sub8/sub16 kernel.
    pub down_sub16: bool,
}

/// `grouped(gp, gs, gn)` of `post`: `native_expert_grouped(L, ...)` for one tier, `L` the layer's native
/// layout and `cap = n * K` groups / entries.
pub(crate) fn plan_expert_groups(
    arena: Arena<'_>,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    formats: &OriginalVerifyExpertFormats,
    site: ExpertGroupSite,
) -> Result<Vec<Launch>> {
    let ExpertGroupSite { layer, rows, tier, .. } = site;
    let n = check_rows(g, rows)?;
    if !knobs.native_experts {
        return unavailable!(
            "expert_groups",
            "S2 Q8_0 scaled experts (moe_grouped_s2) have no window owner; only native experts are bound"
        );
    }
    let blob = formats.blob(layer)?;
    if blob.n_embd != g.n || blob.n_ff != g.ff {
        return Err(Error::InvalidQwenShape);
    }
    let plan = GroupPlan::new(arena, g, rows, tier, n)?;
    let kernels = group_kernels(knobs, &blob, site)?;
    plan.launches(kernels, blob.words(), super::super::chain::flags().tiny)
}

/// The kernels of a layer's formats: the literal ones, or D1's sub-warp down projection (and, in the PCIe pass, the
/// few block rows that the kernels striding over the groups take).
fn group_kernels(knobs: &MoeKnobs, blob: &ExpertBlob, site: ExpertGroupSite) -> Result<GroupKernels> {
    let gate_up = trellis_experts::gate_up_entry(blob.gu_type).ok_or(Error::UnsupportedQwenOperation)?;
    let set = crate::arch_ptx::active_kernel_set();
    let down_entry = trellis_experts::down_entry(set, blob.d_type).ok_or(Error::UnsupportedQwenOperation)?;
    let sub16 = site.down_sub16.then(|| down::kernel_for(blob.d_type, blob.n_ff)).flatten();
    let strided_rows = (site.down_sub16 && site.tier == ExpertTier::Pcie).then_some(down::PCIE_GROUP_ROWS);
    Ok(GroupKernels {
        gate_up,
        fused: fused_gate_up_entry(knobs, blob),
        down: sub16.map_or(DownKernel::Literal(down_entry), DownKernel::Sub16),
        strided_rows,
    })
}

/// The down projection of a layer: the literal window kernel, or D1's group-strided sub-warp kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DownKernel {
    Literal(&'static str),
    Sub16(down::DownSub16),
}

/// The kernels one grouped-expert plan launches for a layer's formats.
#[derive(Clone, Copy, Debug)]
struct GroupKernels {
    gate_up: &'static str,
    /// The fused gate/up + SwiGLU + q8_1 kernel (`GU_SWIGLU`), when the layer's format has one.
    fused: Option<&'static str>,
    down: DownKernel,
    /// D1 in the PCIe pass: the block rows (`grid.y`) of the kernels that stride over the groups, instead of `cap`.
    strided_rows: Option<u32>,
}

/// sm_120 GU_SWIGLU: one launch for gate/up + SwiGLU + q8_1 where the layer's format has the fused kernel
/// (80 dots a row at n_embd 2560, n_ff a multiple of 32).
fn fused_gate_up_entry(knobs: &MoeKnobs, blob: &ExpertBlob) -> Option<&'static str> {
    if knobs.gu_swiglu && blob.n_embd == 2560 && blob.n_ff.is_multiple_of(32) {
        super::super::sm120::gu_swiglu_entry(blob.gu_type)
    } else {
        None
    }
}

/// The plan words, activations and scratch addresses one grouped-expert plan launches over.
struct GroupPlan {
    grp_ptr: u64,
    grp_start: u64,
    n_groups: u64,
    ent_dst: u64,
    ent_tok: u64,
    x_q8_1: u64,
    gate: u64,
    up: u64,
    h: u64,
    hq: u64,
    out: u64,
    n_embd: usize,
    n_ff: usize,
    cap: usize,
}

impl GroupPlan {
    fn new(arena: Arena<'_>, g: &OriginalVerifyGeometry, rows: Rows, tier: ExpertTier, n: usize) -> Result<Self> {
        let layout = PlanLayout::new(g.max_t * g.k);
        let (ptr_word, start_word, count_word) = match tier {
            ExpertTier::Vram => (layout.ptr, layout.start, layout.counts),
            ExpertTier::Pcie => (layout.ptr2, layout.start2, layout.counts + 2),
        };
        let group = rows.group;
        let grp_ptr = plan_word(arena, g, group, ptr_word)?;
        let grp_start = plan_word(arena, g, group, start_word)?;
        let n_groups = plan_word(arena, g, group, count_word)?;
        let ent_dst = plan_word(arena, g, group, layout.dst)?;
        let ent_tok = plan_word(arena, g, group, layout.tok)?;
        let (n_embd, n_ff, tb) = (g.n, g.ff, rows.begin);
        let cap = n * g.k;
        let row_bytes = proj::q8_1_row_bytes(n_embd);
        let x_q8_1 = arena.span("nat_xq", tb * row_bytes, n * row_bytes)?;
        let (fa, scratch_bytes) = expert_scratch(cap, n_ff);
        let scratch = arena.span("hit_scratch", 0, scratch_bytes)?;
        let (gate, up, h, hq) = (scratch, scratch + fa as u64, scratch + 2 * fa as u64, scratch + 3 * fa as u64);
        let out = f32s(arena, "hit_out", tb * g.k * n_embd, cap * n_embd)?;
        Ok(Self { grp_ptr, grp_start, n_groups, ent_dst, ent_tok, x_q8_1, gate, up, h, hq, out, n_embd, n_ff, cap })
    }

    /// The gate/up launches (fused, or gate/up then SwiGLU + quantise) and the down launch.
    fn launches(&self, kernels: GroupKernels, words: Vec<u64>, tiny: bool) -> Result<Vec<Launch>> {
        let mut launches = Vec::with_capacity(4);
        let striding_rows = kernels.strided_rows.unwrap_or(self.cap as u32);
        match kernels.fused {
            Some(entry) => launches.push(self.fused_gate_up(entry, &words, striding_rows)?),
            None => {
                launches.push(self.gate_up(kernels.gate_up, &words)?);
                launches.extend(self.swiglu_quant(tiny)?);
            }
        }
        launches.push(self.down(kernels.down, words, striding_rows)?);
        Ok(launches)
    }

    /// Upstream's 88-byte `NativeExpertLayout` the sm_120 kernels take: the 64 bytes of the window's layout, then
    /// tail_off, had_block (+ padding) and d_signs, all zero.
    fn upstream_layout(words: &[u64]) -> Vec<u64> {
        let mut upstream = words.to_vec();
        upstream.extend([0u64; 3]);
        upstream
    }

    /// SwiGLU + q8_1 quantisation of the gate/up scratch: one chain launch (`tiny`) or the two expert-module ones.
    fn swiglu_quant(&self, tiny: bool) -> Result<Vec<Launch>> {
        let nh = self.cap * self.n_ff;
        let (gate, up, h, hq) = (self.gate, self.up, self.h, self.hq);
        let grid = [nh.div_ceil(256) as u32, 1, 1];
        if tiny {
            let args = vec![A::P(gate), A::P(up), A::P(h), A::P(hq), A::I64(nh as i64)];
            let (chain, entry) = (&super::super::chain::CHAIN, super::super::chain::E_SWIGLU_QUANT);
            return Ok(vec![Launch::new(chain, entry, LaunchExtent::new(grid, [256, 1, 1], 0), args)?]);
        }
        let swiglu_args = vec![A::P(gate), A::P(up), A::P(h), A::I64(nh as i64)];
        let quant_args = vec![A::P(h), A::P(hq), A::I64(nh as i64)];
        Ok(vec![
            Launch::new(&HEAD_IQ_EXPERT, E_SWIGLU_ENTRIES, LaunchExtent::new(grid, [256, 1, 1], 0), swiglu_args)?,
            Launch::new(&HEAD_IQ_EXPERT, E_QUANTIZE_Q8_1, LaunchExtent::new(grid, [256, 1, 1], 0), quant_args)?,
        ])
    }

    /// `striding_rows`: `grid.y`, the kernel strides over the groups.
    fn fused_gate_up(&self, entry: &'static str, words: &[u64], striding_rows: u32) -> Result<Launch> {
        let fused_words = Self::upstream_layout(words);
        let args = vec![
            A::P(self.grp_ptr),
            A::P(self.grp_start),
            A::P(self.n_groups),
            A::P(self.ent_tok),
            A::P(self.x_q8_1),
            A::Words(fused_words),
            A::P(self.hq),
        ];
        let grid = [(self.n_ff / 32) as u32, striding_rows, 1];
        Launch::new(&super::super::sm120::GU_SWIGLU, entry, LaunchExtent::new(grid, [512, 1, 1], 0), args)
    }

    fn gate_up(&self, entry: &'static str, words: &[u64]) -> Result<Launch> {
        let args = vec![
            A::P(self.grp_ptr),
            A::P(self.grp_start),
            A::P(self.n_groups),
            A::P(self.ent_tok),
            A::P(self.x_q8_1),
            A::Words(words.to_vec()),
            A::P(self.gate),
            A::P(self.up),
        ];
        let grid = [(2 * self.n_ff).div_ceil(8) as u32, self.cap as u32, 1];
        Launch::new(trellis_experts::module_of(entry), entry, LaunchExtent::new(grid, [256, 1, 1], 0), args)
    }

    /// The down launch: the literal window kernel, or D1's group-strided sub-warp kernel over upstream's layout.
    fn down(&self, kernel: DownKernel, words: Vec<u64>, striding_rows: u32) -> Result<Launch> {
        match kernel {
            DownKernel::Literal(entry) => {
                let grid = [self.n_embd.div_ceil(8) as u32, self.cap as u32, 1];
                let module = trellis_experts::module_of(entry);
                Launch::new(module, entry, LaunchExtent::new(grid, [256, 1, 1], 0), self.down_args(words))
            }
            DownKernel::Sub16(sub16) => {
                let grid = [self.n_embd.div_ceil(sub16.rows_per_block) as u32, striding_rows, 1];
                let extent = LaunchExtent::new(grid, [256, 1, 1], 0);
                Launch::new(&down::DOWN_SUB16, sub16.entry, extent, self.down_args(Self::upstream_layout(&words)))
            }
        }
    }

    fn down_args(&self, layout_words: Vec<u64>) -> Vec<A> {
        let (ptr, start, groups, dst) = (self.grp_ptr, self.grp_start, self.n_groups, self.ent_dst);
        let layout = A::Words(layout_words);
        vec![A::P(ptr), A::P(start), A::P(groups), A::P(dst), A::P(self.hq), layout, A::P(self.out)]
    }
}

/// `moe_hit_add(parts_ + tb*K*N, hit_out, p_dst, p_counts + 1, cap, N)`:
/// `add_hits_kernel<<<(min(ceil(N/256), 8), cap), 256>>>`.
pub(crate) fn plan_hit_add(arena: Arena<'_>, g: &OriginalVerifyGeometry, rows: Rows) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let layout = PlanLayout::new(g.max_t * g.k);
    let (n_embd, k, tb) = (g.n, g.k, rows.begin);
    let cap = n * k;
    let parts = f32s(arena, "parts", tb * k * n_embd, cap * n_embd)?;
    let hit_out = f32s(arena, "hit_out", tb * k * n_embd, cap * n_embd)?;
    let dst = plan_word(arena, g, rows.group, layout.dst)?;
    let count = plan_word(arena, g, rows.group, layout.counts + 1)?;
    Ok(vec![Launch::new(
        &S2_HITS,
        E_ADD_HITS,
        LaunchExtent::new([n_embd.div_ceil(256).min(8) as u32, cap as u32, 1], [256, 1, 1], 0),
        vec![A::P(parts), A::P(hit_out), A::P(dst), A::P(count), A::I32(n_embd as i32)],
    )?])
}

/// The MoE combine of a group. `batched` is the recorder's `dec_batch && n > 1 && native_combine`: ONE
/// `native_moe_combine_multi` launch (`grid.y` = token). Otherwise `moe_combine_parts` per row:
/// `native_moe_combine` (same kernel, one token) or the legacy double-precision `moe_combine`. The planner calls
/// `plan_combine_from` with the source it chose; the tests pin this form.
#[cfg(test)]
pub(crate) fn plan_combine(
    arena: Arena<'_>,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    rows: Rows,
    batched: bool,
) -> Result<Vec<Launch>> {
    plan_combine_from(arena, g, knobs, (rows, batched), "parts")
}

/// `plan_combine` over the routed products in the arena span `source` (`parts`, or `hit_out` when every product is a
/// VRAM hit and the window records no hit add).
pub(crate) fn plan_combine_from(
    arena: Arena<'_>,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    (rows, batched): (Rows, bool),
    source: &'static str,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    if batched {
        return combine_batched(arena, g, knobs, rows, source);
    }
    let mut out = Vec::with_capacity(n);
    for t in rows.begin..rows.end {
        out.push(combine_row(arena, g, knobs, t, source)?);
    }
    Ok(out)
}

/// The per-row combine launch of row `t`.
fn combine_row(
    arena: Arena<'_>,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    t: usize,
    source: &'static str,
) -> Result<Launch> {
    let (n_embd, k) = (g.n, g.k);
    let parts = f32s(arena, source, t * k * n_embd, k * n_embd)?;
    let w = f32s(arena, "w", t * k, k)?;
    let shared = f32s(arena, "shared", t * n_embd, n_embd)?;
    let bo = f32s(arena, "bo", t * n_embd, n_embd)?;
    if knobs.native_combine {
        combine_native(g, [parts, w, shared, bo], 1)
    } else {
        combine_legacy(g, [parts, w, shared, bo])
    }
}

/// `native_moe_combine` over `tokens` rows of `[parts, w, shared, bo]` (`grid.y` = token).
fn combine_native(g: &OriginalVerifyGeometry, [parts, w, shared, bo]: [u64; 4], tokens: usize) -> Result<Launch> {
    let (n_embd, k) = (g.n, g.k);
    let args = vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I64(n_embd as i64), A::I32(k as i32)];
    Launch::new(
        &COMBINE,
        E_COMBINE,
        LaunchExtent::new([n_embd.div_ceil(256) as u32, tokens as u32, 1], [256, 1, 1], 0),
        args,
    )
}

/// The legacy double-precision `moe_combine` of one row.
fn combine_legacy(g: &OriginalVerifyGeometry, [parts, w, shared, bo]: [u64; 4]) -> Result<Launch> {
    let (n_embd, k) = (g.n, g.k);
    let args = vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I32(n_embd as i32), A::I32(k as i32), A::I32(1)];
    Launch::new(&SHARED, E_MOE_COMBINE, LaunchExtent::new([n_embd.div_ceil(128) as u32, 1, 1], [128, 1, 1], 0), args)
}

/// ONE `native_moe_combine_multi` launch over all rows of the group.
fn combine_batched(
    arena: Arena<'_>,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    rows: Rows,
    source: &'static str,
) -> Result<Vec<Launch>> {
    let n = rows.len();
    let (n_embd, k, tb) = (g.n, g.k, rows.begin);
    if n < 2 || !knobs.native_combine {
        return Err(Error::InvalidQwenShape);
    }
    let parts = f32s(arena, source, tb * k * n_embd, n * k * n_embd)?;
    let w = f32s(arena, "w", tb * k, n * k)?;
    let shared = f32s(arena, "shared", tb * n_embd, n * n_embd)?;
    let bo = f32s(arena, "bo", tb * n_embd, n * n_embd)?;
    Ok(vec![combine_native(g, [parts, w, shared, bo], n)?])
}
