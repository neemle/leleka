//! The literal `Verifier::record_window` call sequence, expressed over a
//! `WindowOps` producer set. The recorder owns ORDER only (which producer runs
//! when, on which rows, with which ring and stamp); every arithmetic kernel
//! belongs to a producer, so a window can never be assembled from prompt-GEMM
//! or per-token forward substitutes. Pure: it is unit-tested with a trace
//! producer, and the real producer (`OriginalVerifyWindowOps`) fails closed on
//! any kernel family that has no genuine capturable owner yet.
use super::window_plan::{Phase, gdn_index, group_rows, is_qsa_layer, qsa_index, ring, schedule};
use crate::{Error, Result};

mod ops;
mod policy;

pub use ops::{ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowOps};
pub use policy::WindowPolicy;

/// Record one T-token window onto `ops`, in the order of `Verifier::record_window` (the caller captures the inputs).
pub fn record_window<O: WindowOps>(
    ops: &mut O,
    policy: &WindowPolicy,
    t: usize,
    groups: usize,
    ple: bool,
) -> Result<()> {
    policy.validate_selected()?;
    check_window_shape(t, groups)?;
    ops.embed()?;
    let layers = ops.layers();
    for step in schedule(groups, layers) {
        let (begin, end) = group_rows(t, groups, step.group);
        let rows = Rows { begin, end, group: step.group };
        match step.phase {
            Phase::Pre => pre(ops, policy, ple, step.layer, rows)?,
            Phase::Post => post(ops, policy, groups, step.layer, rows)?,
        }
    }
    ops.stamp(layers, 0)?;
    ops.head(t)?;
    ops.stamp(layers, 1)
}

fn check_window_shape(t: usize, groups: usize) -> Result<()> {
    if !(1..=8).contains(&t) || !(1..=2).contains(&groups) || (groups == 2 && t < 2) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

fn stamp<O: WindowOps>(ops: &mut O, layer: usize, stage: usize, rows: Rows) -> Result<()> {
    if rows.group == 0 { ops.stamp(layer, stage) } else { Ok(()) }
}

fn pre<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, ple: bool, l: usize, rows: Rows) -> Result<()> {
    pre_read(ops, ple, l, rows)?;
    pre_mixer(ops, policy, l, rows)?;
    pre_ffn(ops, policy, l, rows)
}

/// The start of `pre`: the attention half's hyper-connection read (with the layer-1 PLE block when `ple`).
fn pre_read<O: WindowOps>(ops: &mut O, ple: bool, l: usize, rows: Rows) -> Result<()> {
    stamp(ops, l, 0, rows)?;
    // The previous layer's FFN write, folded into this layer's first read.
    let mut pending = l > 0;
    if l == 1 && ple {
        ops.ple_layer1(rows)?;
        pending = false;
    }
    ops.hc_read(l, HcHalf::Attention, pending, rows)?;
    stamp(ops, l, 1, rows)
}

/// The token mixer of `pre`: the gated delta-net half or the sparse-attention half of the layer.
fn pre_mixer<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, l: usize, rows: Rows) -> Result<()> {
    if !is_qsa_layer(l) {
        pre_gdn(ops, l, rows)?;
    } else {
        pre_qsa(ops, policy, l, rows)?;
    }
    stamp(ops, l, 16, rows)
}

/// The end of `pre`: the FFN half's read, router, doorbell, shared expert and expert-input quantization.
fn pre_ffn<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, l: usize, rows: Rows) -> Result<()> {
    let n = rows.len();
    ops.hc_read(l, HcHalf::Ffn, true, rows)?;
    // One router launch pair for the window's rows (NE == 512, K == 10) instead of 2 per token.
    ops.router(l, rows, policy.dec_batch && n > 1 && policy.native_router)?;
    ops.doorbell(rows)?;
    stamp(ops, l, 17, rows)?;
    ops.shared_expert(l, rows, policy.dec_batch)?;
    ops.quantize_expert_input(l, rows)?;
    stamp(ops, l, 18, rows)
}

/// The gated delta-net half of `pre`: QKV and gate projections, conv, alpha/beta, recurrence, output projection.
fn pre_gdn<O: WindowOps>(ops: &mut O, l: usize, rows: Rows) -> Result<()> {
    let g = gdn_index(l).ok_or(Error::InvalidQwenShape)?;
    pre_gdn_front(ops, l, g, rows)?;
    pre_gdn_back(ops, l, g, rows)
}

/// The QKV projection, conv and alpha/beta of the gated delta-net half.
fn pre_gdn_front<O: WindowOps>(ops: &mut O, l: usize, g: usize, rows: Rows) -> Result<()> {
    ops.quantize_q8_1(l, QuantSource::Mixed, rows)?;
    ops.mmvq(l, Projection::GdnQkv, rows)?;
    stamp(ops, l, 2, rows)?;
    ops.gdn_conv(g, rows)?;
    stamp(ops, l, 3, rows)?;
    ops.gdn_alpha_beta(g, rows)?;
    stamp(ops, l, 4, rows)
}

/// The gate projection, recurrence and output projection of the gated delta-net half.
fn pre_gdn_back<O: WindowOps>(ops: &mut O, l: usize, g: usize, rows: Rows) -> Result<()> {
    ops.mmvq(l, Projection::GdnGate, rows)?;
    stamp(ops, l, 5, rows)?;
    ops.gdn_recurrence(g, rows)?;
    stamp(ops, l, 6, rows)?;
    ops.quantize_q8_1(l, QuantSource::GdnY, rows)?;
    ops.mmvq(l, Projection::GdnOut, rows)
}

/// The sparse-attention half of `pre`: K/V and indexer projections and appends, then the query path and attention.
fn pre_qsa<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, l: usize, rows: Rows) -> Result<()> {
    let q = qsa_index(l).ok_or(Error::InvalidQwenShape)?;
    let batched = policy.dec_batch && rows.len() > 1;
    pre_qsa_project(ops, l, q, (rows, batched))?;
    pre_qsa_append(ops, l, q, rows)?;
    pre_qsa_attention(ops, l, q, (rows, batched))
}

/// The K/V and indexer-K projections of the sparse-attention half, up to the K norm and RoPE.
fn pre_qsa_project<O: WindowOps>(ops: &mut O, l: usize, q: usize, (rows, batched): (Rows, bool)) -> Result<()> {
    ops.quantize_q8_1(l, QuantSource::Mixed, rows)?;
    ops.qsa_index_k(q, rows, batched)?;
    stamp(ops, l, 7, rows)?;
    ops.mmvq(l, Projection::QsaK, rows)?;
    ops.mmvq(l, Projection::QsaV, rows)?;
    ops.qsa_k_norm_rope(q, rows, batched)?;
    stamp(ops, l, 8, rows)
}

/// The tail snapshot (first group only) and the K/V and indexer appends of the sparse-attention half.
fn pre_qsa_append<O: WindowOps>(ops: &mut O, l: usize, q: usize, rows: Rows) -> Result<()> {
    if rows.group == 0 {
        ops.qsa_tail_snapshot(q)?;
    }
    ops.qsa_kv_append(q, rows)?;
    ops.qsa_indexer_append(q, rows)?;
    stamp(ops, l, 9, rows)
}

/// The query path, block selection, resolve, decode attention, gate and output projection.
fn pre_qsa_attention<O: WindowOps>(ops: &mut O, l: usize, q: usize, (rows, batched): (Rows, bool)) -> Result<()> {
    ops.mmvq(l, Projection::QsaQ, rows)?;
    ops.qsa_q_path(q, rows, batched)?;
    ops.qsa_index_q_path(q, rows, batched)?;
    stamp(ops, l, 10, rows)?;
    ops.qsa_block_scores_topk(q, rows)?;
    stamp(ops, l, 11, rows)?;
    pre_qsa_attend(ops, l, q, (rows, batched))
}

/// The resolve, decode attention, gate and output projection of the sparse-attention half.
fn pre_qsa_attend<O: WindowOps>(ops: &mut O, l: usize, q: usize, (rows, batched): (Rows, bool)) -> Result<()> {
    ops.qsa_kv_resolve(q, rows)?;
    stamp(ops, l, 12, rows)?;
    ops.qsa_decode_attention(q, rows)?;
    stamp(ops, l, 13, rows)?;
    ops.qsa_gate(q, rows, batched)?;
    stamp(ops, l, 14, rows)?;
    ops.quantize_q8_1(l, QuantSource::Attention, rows)?;
    ops.mmvq(l, Projection::QsaOut, rows)
}

fn post<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, groups: usize, l: usize, rows: Rows) -> Result<()> {
    let ring = ring(l, groups, rows.group);
    if policy.resident_only {
        return post_resident(ops, policy, ring, l, rows);
    }
    post_vram(ops, ring, l, rows)?;
    post_pcie(ops, policy, ring, l, rows)?;
    post_combine(ops, policy, l, rows)
}

/// `post` of a window whose experts are all in the VRAM tier: the plan, the VRAM groups and the combine over their
/// outputs. Nothing is staged, so there is no copy, PCIe group, CPU wait, mapped row copy or hit add.
fn post_resident<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, ring: u32, l: usize, rows: Rows) -> Result<()> {
    ops.wait_plan(ring, rows)?;
    stamp(ops, l, 19, rows)?;
    ops.expert_groups(l, rows, ExpertTier::Vram)?;
    // the PCIe and CPU stages are empty: their stamps follow at once so the profile keeps its stage layout
    for stage in 20..=23 {
        stamp(ops, l, stage, rows)?;
    }
    post_final(ops, policy, l, rows)
}

/// The start of `post`: wait for the plan, run the VRAM-tier experts, wait for the copies.
fn post_vram<O: WindowOps>(ops: &mut O, ring: u32, l: usize, rows: Rows) -> Result<()> {
    ops.wait_plan(ring, rows)?;
    stamp(ops, l, 19, rows)?;
    ops.expert_groups(l, rows, ExpertTier::Vram)?;
    stamp(ops, l, 20, rows)?;
    ops.wait_copies(ring)
}

/// The PCIe-tier experts of `post` (staged first in the copy-kernel mode), then wait for the CPU experts.
fn post_pcie<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, ring: u32, l: usize, rows: Rows) -> Result<()> {
    if policy.pcie_mode == 2 {
        ops.pcie_stage(l, rows)?;
    }
    stamp(ops, l, 21, rows)?;
    ops.expert_groups(l, rows, ExpertTier::Pcie)?;
    stamp(ops, l, 22, rows)?;
    ops.wait_cpu(ring)?;
    stamp(ops, l, 23, rows)
}

/// The end of `post`: the CPU rows, the hit add, the combine and (last layer) the final residual write.
fn post_combine<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, l: usize, rows: Rows) -> Result<()> {
    ops.copy_cpu_rows(rows, policy.dec_batch)?;
    ops.hit_add(rows)?;
    post_final(ops, policy, l, rows)
}

/// The combine and (last layer) the final residual write.
fn post_final<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, l: usize, rows: Rows) -> Result<()> {
    let n = rows.len();
    ops.combine(l, rows, policy.dec_batch && n > 1 && policy.native_combine)?;
    stamp(ops, l, 24, rows)?;
    if l + 1 == ops.layers() {
        ops.final_write(rows)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
