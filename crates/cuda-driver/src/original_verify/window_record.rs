//! The literal `Verifier::record_window` call sequence, expressed over a
//! `WindowOps` producer set. The recorder owns ORDER only (which producer runs
//! when, on which rows, with which ring and stamp); every arithmetic kernel
//! belongs to a producer, so a window can never be assembled from prompt-GEMM
//! or per-token forward substitutes. Pure: it is unit-tested with a trace
//! producer, and the real producer (`OriginalVerifyWindowOps`) fails closed on
//! any kernel family that has no genuine capturable owner yet.
use super::window_plan::{Phase, gdn_index, group_rows, is_qsa_layer, qsa_index, ring, schedule};
use crate::{Error, Result};

/// Rows `[begin, end)` of one split-window group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub begin: usize,
    pub end: usize,
    pub group: usize,
}
impl Rows {
    pub fn len(&self) -> usize {
        self.end - self.begin
    }
    pub fn is_empty(&self) -> bool {
        self.end == self.begin
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcHalf {
    /// `hc_attn_*`: reads the residual before the mixer.
    Attention,
    /// `hc_ffn_*`: reads after the mixer's write was folded in.
    Ffn,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantSource {
    /// `mixed_` (the hc read output).
    Mixed,
    /// GDN `y_` (the gated delta-net output norm).
    GdnY,
    /// QSA gated attention `attn32_`.
    Attention,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    GdnQkv,
    GdnGate,
    GdnOut,
    QsaK,
    QsaV,
    QsaQ,
    QsaOut,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTier {
    /// Experts resident in the VRAM tier (`p_ptr`, `p_start`, `p_counts`).
    Vram,
    /// The PCIe share, staged by DMA, a copy kernel or read mapped (`p_ptr2`...).
    Pcie,
}

/// Process-wide Original configuration fixed before any capture. The selected
/// mode17 values are `WindowPolicy::mode17()`; anything the recorder cannot
/// reproduce literally is refused by `validate_selected`, never approximated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowPolicy {
    /// STRATA_DEC_BATCH (default on): one multi-row launch where the single-row
    /// arithmetic is identical.
    pub dec_batch: bool,
    pub native_router: bool,
    pub native_combine: bool,
    /// `expert_layout().native`: GGUF-format experts (else S2 Q8_0 scaled).
    pub native_experts: bool,
    /// `Verifier::set_pcie_mode`: 0 DMA to staging, 1 mapped arena, 2 copy kernel.
    pub pcie_mode: u8,
    /// STRATA_VERIFY_DEVICE_PLAN (E-6): resident-only layers planned on the device.
    pub device_plan: bool,
    /// A control vector covering any layer.
    pub cvec: bool,
    /// KV formats other than the canonical INT8 pools (q4 / hybrid / rotated).
    pub non_int8_kv: bool,
    /// Keyless / traced / layer-split variants.
    pub variant: bool,
    /// Process-wide MMVQ column layout (`native_mmvq_set_multi_exact`, `STRATA_OLD_IQ_MMVQ`), fixed before capture.
    pub dispatch: crate::NativeHeadDispatch,
    /// `layer_set_native_bf16` (`--native-bf16`): router logits through the pinned BF16 MMVF.
    pub native_bf16: bool,
    /// `shared_expert_set_native_bf16` (`--native-bf16-extra`): the shared expert's scalar gate through MMVF.
    pub native_bf16_extra: bool,
    /// `gr_set_native_mmvf` (`--native`): the final residual write and the head mix.
    pub native_mmvf: bool,
    /// `ple_set_native_bf16` + `ple_set_native_postops` (`--native`).
    pub native_ple: bool,
    /// `fused_gr_variant()` the card's `fused_gr_check` settled on (`STRATA_HC_SPLIT`: unset = staged).
    pub gr_variant: super::gr::GrVariant,
    /// Process-wide QSA branch configuration (native QSA / RoPE, INT8 streamed KV, multi-query scores).
    pub qsa: super::qsa::OriginalVerifyQsaPolicy,
    /// sm_120 `GU_SWIGLU` (`sm120_gu_swiglu.cu`): gate/up, SwiGLU and q8_1 of the routed experts in one launch where
    /// the layer's gate/up format has the fused kernel. Off in `mode17()`; `record_literal_window` resolves it from the
    /// card and `LELEKA_SM120_GU_SWIGLU`.
    pub gu_swiglu: bool,
    /// The parts of the graph that run on the side streams (`SIDE_MIXER` and the shared-expert fork).
    pub side: super::sm120::SideBranches,
    pub ffn: super::ffn::FfnSwitches,
    /// Every routed expert of every layer is in the VRAM tier (the placement keeps the whole set): `post` records only
    /// the plan wait, the VRAM groups and the combine, which reads the VRAM hits (`hit_out`) in place. The PCIe and CPU
    /// legs (copy waits, PCIe groups, CPU wait, mapped row copy, hit add) are not recorded; the host refuses any plan
    /// with a PCIe or CPU entry for such a window (`OriginalVerifyCpuSink::require_resident_only`).
    pub resident_only: bool,
}
impl WindowPolicy {
    pub const fn mode17() -> Self {
        Self {
            dec_batch: true,
            native_router: true,
            native_combine: true,
            native_experts: true,
            pcie_mode: 0,
            device_plan: false,
            cvec: false,
            non_int8_kv: false,
            variant: false,
            dispatch: crate::NativeHeadDispatch { multi_exact: true, old_iq: false },
            native_bf16: true,
            native_bf16_extra: true,
            native_mmvf: true,
            native_ple: true,
            gr_variant: super::gr::GrVariant::Staged,
            qsa: super::qsa::OriginalVerifyQsaPolicy::mode17(),
            gu_swiglu: false,
            side: super::sm120::SideBranches::NONE,
            ffn: super::ffn::FfnSwitches::NONE,
            resident_only: false,
        }
    }
    pub fn validate_selected(&self) -> Result<()> {
        if self.pcie_mode > 2 {
            return Err(Error::InvalidQwenShape);
        }
        // the FFN switches rewrite the CPU leg's row copy and hit add, which a resident-only window does not record
        if self.resident_only && (self.ffn.wait_m_rows || self.ffn.hits_in_combine) {
            return Err(Error::UnsupportedQwenOperation);
        }
        if self.device_plan || self.cvec || self.non_int8_kv || self.variant {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.qsa.validate()
    }
}

/// One producer per Strata call of `record_window`. Implementations enqueue onto the actual capture stream of the
/// T-window graph; they may refuse (fail closed) but must never substitute different arithmetic.
pub trait WindowOps {
    /// Embedding gather of the staged tokens broadcast to the hc streams.
    fn embed(&mut self) -> Result<()>;
    /// `gpu_stamp` (STRATA_VERIFY_PROFILE); the recorder calls it for group 0 only.
    fn stamp(&mut self, layer: usize, stage: usize) -> Result<()>;
    /// Layer 1 PLE block per token: pending write, `ple_block`, history advance, snapshot.
    fn ple_layer1(&mut self, rows: Rows) -> Result<()>;
    /// Fused hyper-connection read. `apply` folds the previous layer's pending write.
    fn hc_read(&mut self, layer: usize, half: HcHalf, apply: bool, rows: Rows) -> Result<()>;
    fn quantize_q8_1(&mut self, layer: usize, source: QuantSource, rows: Rows) -> Result<()>;
    fn mmvq(&mut self, layer: usize, projection: Projection, rows: Rows) -> Result<()>;
    // ---- GDN (journal-owned conv / alpha-beta / recurrence)
    fn gdn_conv(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn gdn_alpha_beta(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn gdn_recurrence(&mut self, layer: usize, rows: Rows) -> Result<()>;
    // ---- QSA (`batched` = STRATA_DEC_BATCH && n > 1 && native QSA/RoPE && !kv_q4)
    fn qsa_index_k(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn qsa_k_norm_rope(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn qsa_tail_snapshot(&mut self, layer: usize) -> Result<()>;
    fn qsa_kv_append(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_indexer_append(&mut self, layer: usize, rows: Rows) -> Result<()>;
    /// q/gate split + q norm + RoPE.
    fn qsa_q_path(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    /// indexer query projection + norm + RoPE.
    fn qsa_index_q_path(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn qsa_block_scores_topk(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_kv_resolve(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_decode_attention(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_gate(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    // ---- FFN
    /// Router logits + top-10 (multi-row only when `batched`).
    fn router(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    /// Group doorbell: publishes the layer's mixed/ids/weights to the mapped rows.
    fn doorbell(&mut self, rows: Rows) -> Result<()>;
    fn shared_expert(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    /// Activation quantization consumed by the routed experts (nat q8_1 / S2 q8_0 scaled).
    fn quantize_expert_input(&mut self, layer: usize, rows: Rows) -> Result<()>;
    // ---- post
    /// `wait_flag_ge(flag A, ring)` then the mapped plan block copy.
    fn wait_plan(&mut self, ring: u32, rows: Rows) -> Result<()>;
    fn expert_groups(&mut self, layer: usize, rows: Rows, tier: ExpertTier) -> Result<()>;
    fn wait_copies(&mut self, ring: u32) -> Result<()>;
    /// `pcie_mode == 2`: stage the PCIe blobs with a copy kernel and rebase pointers.
    fn pcie_stage(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn wait_cpu(&mut self, ring: u32) -> Result<()>;
    /// Only the CPU rows cross PCIe when `dec_batch`.
    fn copy_cpu_rows(&mut self, rows: Rows, only_cpu_hits: bool) -> Result<()>;
    fn hit_add(&mut self, rows: Rows) -> Result<()>;
    fn combine(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn layers(&self) -> usize; // trunk layers of the model
    /// The final layer's residual write per token (no control vector).
    fn final_write(&mut self, rows: Rows) -> Result<()>;
    /// `output_hc_*` mixing per token, then quantize ALL T, MMVQ ALL T, greedy argmax.
    fn head(&mut self, rows: usize) -> Result<()>;
}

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
#[path = "../original_verify_window_record/tests.rs"]
mod tests;
