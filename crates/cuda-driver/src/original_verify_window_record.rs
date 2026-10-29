//! The literal `Verifier::record_window` call sequence, expressed over a
//! `WindowOps` producer set. The recorder owns ORDER only (which producer runs
//! when, on which rows, with which ring and stamp); every arithmetic kernel
//! belongs to a producer, so a window can never be assembled from prompt-GEMM
//! or per-token forward substitutes. Pure: it is unit-tested with a trace
//! producer, and the real producer (`OriginalVerifyWindowOps`) fails closed on
//! any kernel family that has no genuine capturable owner yet.
use super::window_plan::{
    Phase, WINDOW_LAYERS, gdn_index, group_rows, is_qsa_layer, qsa_index, ring, schedule,
};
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
    /// sm_120 `GU_SWIGLU` (`sm120_gu_swiglu.cu`): gate/up, SwiGLU and q8_1 of the routed experts in one launch where the layer's gate/up format has the
    /// fused kernel. Off in `mode17()`; `record_literal_window` resolves it from the card and `LELEKA_SM120_GU_SWIGLU`.
    pub gu_swiglu: bool,
    /// sm_120 `SIDE_MIXER` (GDN part of upstream's `STRATA_SIDE_MIXER=2`): the GDN gates and gate projection on side streams of the window's graph.
    pub side_mixer: bool,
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
            side_mixer: false,
        }
    }
    pub fn validate_selected(&self) -> Result<()> {
        if self.pcie_mode > 2 {
            return Err(Error::InvalidQwenShape);
        }
        if self.device_plan || self.cvec || self.non_int8_kv || self.variant {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.qsa.validate()

    }
}

/// One producer per Strata call of `record_window`. Implementations enqueue onto
/// the actual capture stream of the T-window graph; they may refuse (fail
/// closed) but must never substitute different arithmetic.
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
    /// The final layer's residual write per token (no control vector).
    fn final_write(&mut self, rows: Rows) -> Result<()>;
    /// `output_hc_*` mixing per token, then quantize ALL T, MMVQ ALL T, greedy argmax.
    fn head(&mut self, rows: usize) -> Result<()>;
}

/// Record one T-token window onto `ops`, exactly in the order of
/// `Verifier::record_window` (inputs are captured by the caller).
pub fn record_window<O: WindowOps>(
    ops: &mut O,
    policy: &WindowPolicy,
    t: usize,
    groups: usize,
    ple: bool,
) -> Result<()> {
    policy.validate_selected()?;
    if !(1..=8).contains(&t) || !(1..=2).contains(&groups) || (groups == 2 && t < 2) {
        return Err(Error::InvalidQwenShape);
    }
    ops.embed()?;
    for step in schedule(groups, WINDOW_LAYERS) {
        let (begin, end) = group_rows(t, groups, step.group);
        let rows = Rows { begin, end, group: step.group };
        match step.phase {
            Phase::Pre => pre(ops, policy, ple, step.layer, rows)?,
            Phase::Post => post(ops, policy, groups, step.layer, rows)?,
        }
    }
    ops.stamp(WINDOW_LAYERS, 0)?;
    ops.head(t)?;
    ops.stamp(WINDOW_LAYERS, 1)
}

fn stamp<O: WindowOps>(ops: &mut O, layer: usize, stage: usize, rows: Rows) -> Result<()> {
    if rows.group == 0 { ops.stamp(layer, stage) } else { Ok(()) }
}

fn pre<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, ple: bool, l: usize, rows: Rows) -> Result<()> {
    let n = rows.len();
    stamp(ops, l, 0, rows)?;
    // The previous layer's FFN write, folded into this layer's first read.
    let mut pending = l > 0;
    if l == 1 && ple {
        ops.ple_layer1(rows)?;
        pending = false;
    }
    ops.hc_read(l, HcHalf::Attention, pending, rows)?;
    stamp(ops, l, 1, rows)?;
    if !is_qsa_layer(l) {
        let g = gdn_index(l).ok_or(Error::InvalidQwenShape)?;
        ops.quantize_q8_1(l, QuantSource::Mixed, rows)?;
        ops.mmvq(l, Projection::GdnQkv, rows)?;
        stamp(ops, l, 2, rows)?;
        ops.gdn_conv(g, rows)?;
        stamp(ops, l, 3, rows)?;
        ops.gdn_alpha_beta(g, rows)?;
        stamp(ops, l, 4, rows)?;
        ops.mmvq(l, Projection::GdnGate, rows)?;
        stamp(ops, l, 5, rows)?;
        ops.gdn_recurrence(g, rows)?;
        stamp(ops, l, 6, rows)?;
        ops.quantize_q8_1(l, QuantSource::GdnY, rows)?;
        ops.mmvq(l, Projection::GdnOut, rows)?;
    } else {
        let q = qsa_index(l).ok_or(Error::InvalidQwenShape)?;
        let batched = policy.dec_batch && n > 1;
        ops.quantize_q8_1(l, QuantSource::Mixed, rows)?;
        ops.qsa_index_k(q, rows, batched)?;
        stamp(ops, l, 7, rows)?;
        ops.mmvq(l, Projection::QsaK, rows)?;
        ops.mmvq(l, Projection::QsaV, rows)?;
        ops.qsa_k_norm_rope(q, rows, batched)?;
        stamp(ops, l, 8, rows)?;
        if rows.group == 0 {
            ops.qsa_tail_snapshot(q)?;
        }
        ops.qsa_kv_append(q, rows)?;
        ops.qsa_indexer_append(q, rows)?;
        stamp(ops, l, 9, rows)?;
        ops.mmvq(l, Projection::QsaQ, rows)?;
        ops.qsa_q_path(q, rows, batched)?;
        ops.qsa_index_q_path(q, rows, batched)?;
        stamp(ops, l, 10, rows)?;
        ops.qsa_block_scores_topk(q, rows)?;
        stamp(ops, l, 11, rows)?;
        ops.qsa_kv_resolve(q, rows)?;
        stamp(ops, l, 12, rows)?;
        ops.qsa_decode_attention(q, rows)?;
        stamp(ops, l, 13, rows)?;
        ops.qsa_gate(q, rows, batched)?;
        stamp(ops, l, 14, rows)?;
        ops.quantize_q8_1(l, QuantSource::Attention, rows)?;
        ops.mmvq(l, Projection::QsaOut, rows)?;
    }
    stamp(ops, l, 16, rows)?;
    ops.hc_read(l, HcHalf::Ffn, true, rows)?;
    // One router launch pair for the window's rows (NE == 512, K == 10) instead of 2 per token.
    ops.router(l, rows, policy.dec_batch && n > 1 && policy.native_router)?;
    ops.doorbell(rows)?;
    stamp(ops, l, 17, rows)?;
    ops.shared_expert(l, rows, policy.dec_batch)?;
    ops.quantize_expert_input(l, rows)?;
    stamp(ops, l, 18, rows)
}

fn post<O: WindowOps>(ops: &mut O, policy: &WindowPolicy, groups: usize, l: usize, rows: Rows) -> Result<()> {
    let n = rows.len();
    let ring = ring(l, groups, rows.group);
    ops.wait_plan(ring, rows)?;
    stamp(ops, l, 19, rows)?;
    ops.expert_groups(l, rows, ExpertTier::Vram)?;
    stamp(ops, l, 20, rows)?;
    ops.wait_copies(ring)?;
    if policy.pcie_mode == 2 {
        ops.pcie_stage(l, rows)?;
    }
    stamp(ops, l, 21, rows)?;
    ops.expert_groups(l, rows, ExpertTier::Pcie)?;
    stamp(ops, l, 22, rows)?;
    ops.wait_cpu(ring)?;
    stamp(ops, l, 23, rows)?;
    ops.copy_cpu_rows(rows, policy.dec_batch)?;
    ops.hit_add(rows)?;
    ops.combine(l, rows, policy.dec_batch && n > 1 && policy.native_combine)?;
    stamp(ops, l, 24, rows)?;
    if l == WINDOW_LAYERS - 1 {
        ops.final_write(rows)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Trace {
        log: Vec<String>,
        fail_at: Option<String>,
    }
    impl Trace {
        fn note(&mut self, s: String) -> Result<()> {
            let fail = self.fail_at.as_deref().is_some_and(|f| s.split_whitespace().next() == Some(f));
            self.log.push(s);
            if fail { Err(Error::InvalidDriverValue("trace")) } else { Ok(()) }
        }
    }
    fn r(rows: Rows) -> String {
        format!("{}..{}g{}", rows.begin, rows.end, rows.group)
    }
    impl WindowOps for Trace {
        fn embed(&mut self) -> Result<()> { self.note("embed".into()) }
        fn stamp(&mut self, l: usize, s: usize) -> Result<()> { self.note(format!("stamp {l}.{s}")) }
        fn ple_layer1(&mut self, x: Rows) -> Result<()> { self.note(format!("ple {}", r(x))) }
        fn hc_read(&mut self, l: usize, h: HcHalf, a: bool, x: Rows) -> Result<()> {
            self.note(format!("hc {l} {:?} apply={a} {}", h, r(x)))
        }
        fn quantize_q8_1(&mut self, l: usize, s: QuantSource, x: Rows) -> Result<()> { self.note(format!("quant {l} {s:?} {}", r(x))) }
        fn mmvq(&mut self, l: usize, p: Projection, x: Rows) -> Result<()> { self.note(format!("mmvq {l} {p:?} {}", r(x))) }
        fn gdn_conv(&mut self, g: usize, x: Rows) -> Result<()> { self.note(format!("conv g{g} {}", r(x))) }
        fn gdn_alpha_beta(&mut self, g: usize, x: Rows) -> Result<()> { self.note(format!("ab g{g} {}", r(x))) }
        fn gdn_recurrence(&mut self, g: usize, x: Rows) -> Result<()> { self.note(format!("rec g{g} {}", r(x))) }
        fn qsa_index_k(&mut self, q: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("idxk q{q} {} b={b}", r(x))) }
        fn qsa_k_norm_rope(&mut self, q: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("knr q{q} {} b={b}", r(x))) }
        fn qsa_tail_snapshot(&mut self, q: usize) -> Result<()> { self.note(format!("tail q{q}")) }
        fn qsa_kv_append(&mut self, q: usize, x: Rows) -> Result<()> { self.note(format!("kv q{q} {}", r(x))) }
        fn qsa_indexer_append(&mut self, q: usize, x: Rows) -> Result<()> { self.note(format!("iapp q{q} {}", r(x))) }
        fn qsa_q_path(&mut self, q: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("qpath q{q} {} b={b}", r(x))) }
        fn qsa_index_q_path(&mut self, q: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("iqpath q{q} {} b={b}", r(x))) }
        fn qsa_block_scores_topk(&mut self, q: usize, x: Rows) -> Result<()> { self.note(format!("scores q{q} {}", r(x))) }
        fn qsa_kv_resolve(&mut self, q: usize, x: Rows) -> Result<()> { self.note(format!("resolve q{q} {}", r(x))) }
        fn qsa_decode_attention(&mut self, q: usize, x: Rows) -> Result<()> { self.note(format!("attn q{q} {}", r(x))) }
        fn qsa_gate(&mut self, q: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("gate q{q} {} b={b}", r(x))) }
        fn router(&mut self, l: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("router {l} {} b={b}", r(x))) }
        fn doorbell(&mut self, x: Rows) -> Result<()> { self.note(format!("doorbell {}", r(x))) }
        fn shared_expert(&mut self, l: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("shared {l} {} b={b}", r(x))) }
        fn quantize_expert_input(&mut self, l: usize, x: Rows) -> Result<()> { self.note(format!("xq {l} {}", r(x))) }
        fn wait_plan(&mut self, ring: u32, x: Rows) -> Result<()> { self.note(format!("waitA {ring} {}", r(x))) }
        fn expert_groups(&mut self, l: usize, x: Rows, t: ExpertTier) -> Result<()> { self.note(format!("experts {l} {t:?} {}", r(x))) }
        fn wait_copies(&mut self, ring: u32) -> Result<()> { self.note(format!("waitB {ring}")) }
        fn pcie_stage(&mut self, l: usize, x: Rows) -> Result<()> { self.note(format!("stage {l} {}", r(x))) }
        fn wait_cpu(&mut self, ring: u32) -> Result<()> { self.note(format!("waitM {ring}")) }
        fn copy_cpu_rows(&mut self, x: Rows, only: bool) -> Result<()> { self.note(format!("cpurows {} only={only}", r(x))) }
        fn hit_add(&mut self, x: Rows) -> Result<()> { self.note(format!("hitadd {}", r(x))) }
        fn combine(&mut self, l: usize, x: Rows, b: bool) -> Result<()> { self.note(format!("combine {l} {} b={b}", r(x))) }
        fn final_write(&mut self, x: Rows) -> Result<()> { self.note(format!("final {}", r(x))) }
        fn head(&mut self, t: usize) -> Result<()> { self.note(format!("head {t}")) }
    }

    fn record(t: usize, groups: usize, ple: bool) -> Vec<String> {
        let mut o = Trace::default();
        record_window(&mut o, &WindowPolicy::mode17(), t, groups, ple).unwrap();
        o.log
    }
    fn index_of(log: &[String], prefix: &str) -> usize {
        log.iter().position(|s| s.starts_with(prefix)).unwrap_or_else(|| panic!("{prefix} missing"))
    }

    #[test]
    fn policy_refuses_what_it_cannot_reproduce_literally() {
        let mut p = WindowPolicy::mode17();
        assert!(p.validate_selected().is_ok());
        for f in [
            |p: &mut WindowPolicy| p.device_plan = true,
            |p: &mut WindowPolicy| p.cvec = true,
            |p: &mut WindowPolicy| p.non_int8_kv = true,
            |p: &mut WindowPolicy| p.variant = true,
        ] {
            let mut q = p;
            f(&mut q);
            assert_eq!(q.validate_selected(), Err(Error::UnsupportedQwenOperation));
        }
        p.pcie_mode = 3;
        assert_eq!(p.validate_selected(), Err(Error::InvalidQwenShape));
    }

    #[test]
    fn rejects_invalid_window_shapes() {
        let mut o = Trace::default();
        let p = WindowPolicy::mode17();
        assert!(record_window(&mut o, &p, 0, 1, false).is_err());
        assert!(record_window(&mut o, &p, 9, 1, false).is_err());
        assert!(record_window(&mut o, &p, 1, 2, false).is_err());
        assert!(record_window(&mut o, &p, 4, 3, false).is_err());
        assert!(o.log.is_empty(), "nothing is recorded before the shape is admitted");
    }

    #[test]
    fn gdn_layer_runs_the_literal_pre_sequence() {
        let log = record(3, 1, false);
        // layer 0 (GDN): stamps 0..6 interleaved with the producers, no pending write, then out-projection
        let first: Vec<&str> = log.iter().map(String::as_str).skip(1).take(17).collect();
        assert_eq!(
            first,
            [
                "stamp 0.0",
                "hc 0 Attention apply=false 0..3g0",
                "stamp 0.1",
                "quant 0 Mixed 0..3g0",
                "mmvq 0 GdnQkv 0..3g0",
                "stamp 0.2",
                "conv g0 0..3g0",
                "stamp 0.3",
                "ab g0 0..3g0",
                "stamp 0.4",
                "mmvq 0 GdnGate 0..3g0",
                "stamp 0.5",
                "rec g0 0..3g0",
                "stamp 0.6",
                "quant 0 GdnY 0..3g0",
                "mmvq 0 GdnOut 0..3g0",
                "stamp 0.16"
            ]
        );
        assert_eq!(log[0], "embed");
    }

    #[test]
    fn qsa_layer_runs_the_literal_pre_sequence_with_batched_rows() {
        let log = record(4, 1, false);
        let start = index_of(&log, "stamp 3.0");
        let end = index_of(&log, "stamp 3.16") + 1;
        let seq: Vec<&str> = log[start..end].iter().map(String::as_str).collect();
        assert_eq!(
            seq,
            [
                "stamp 3.0",
                "hc 3 Attention apply=true 0..4g0",
                "stamp 3.1",
                "quant 3 Mixed 0..4g0",
                "idxk q0 0..4g0 b=true",
                "stamp 3.7",
                "mmvq 3 QsaK 0..4g0",
                "mmvq 3 QsaV 0..4g0",
                "knr q0 0..4g0 b=true",
                "stamp 3.8",
                "tail q0",
                "kv q0 0..4g0",
                "iapp q0 0..4g0",
                "stamp 3.9",
                "mmvq 3 QsaQ 0..4g0",
                "qpath q0 0..4g0 b=true",
                "iqpath q0 0..4g0 b=true",
                "stamp 3.10",
                "scores q0 0..4g0",
                "stamp 3.11",
                "resolve q0 0..4g0",
                "stamp 3.12",
                "attn q0 0..4g0",
                "stamp 3.13",
                "gate q0 0..4g0 b=true",
                "stamp 3.14",
                "quant 3 Attention 0..4g0",
                "mmvq 3 QsaOut 0..4g0",
                "stamp 3.16"
            ]
        );
    }

    #[test]
    fn single_row_windows_are_never_batched() {
        let log = record(1, 1, false);
        assert!(log.iter().any(|s| s == "idxk q0 0..1g0 b=false"));
        assert!(log.iter().any(|s| s == "router 0 0..1g0 b=false"));
        assert!(log.iter().any(|s| s == "combine 0 0..1g0 b=false"));
        assert!(!log.iter().any(|s| s.contains("b=true") && !s.starts_with("shared")));
        // shared expert follows dec_batch, not the row count
        assert!(log.iter().any(|s| s == "shared 0 0..1g0 b=true"));
    }

    #[test]
    fn ffn_half_router_doorbell_shared_and_expert_input_precede_the_ring_wait() {
        let log = record(2, 1, false);
        let seq: Vec<&str> =
            log[index_of(&log, "stamp 0.16")..index_of(&log, "stamp 0.18") + 1].iter().map(String::as_str).collect();
        assert_eq!(
            seq,
            [
                "stamp 0.16",
                "hc 0 Ffn apply=true 0..2g0",
                "router 0 0..2g0 b=true",
                "doorbell 0..2g0",
                "stamp 0.17",
                "shared 0 0..2g0 b=true",
                "xq 0 0..2g0",
                "stamp 0.18"
            ]
        );
    }

    #[test]
    fn post_sequence_waits_the_three_flags_in_order_with_the_layers_ring() {
        let log = record(2, 1, false);
        let from = index_of(&log, "waitA 1");
        let to = index_of(&log, "stamp 0.24") + 1;
        let seq: Vec<&str> = log[from..to].iter().map(String::as_str).collect();
        assert_eq!(
            seq,
            [
                "waitA 1 0..2g0",
                "stamp 0.19",
                "experts 0 Vram 0..2g0",
                "stamp 0.20",
                "waitB 1",
                "stamp 0.21",
                "experts 0 Pcie 0..2g0",
                "stamp 0.22",
                "waitM 1",
                "stamp 0.23",
                "cpurows 0..2g0 only=true",
                "hitadd 0..2g0",
                "combine 0 0..2g0 b=true",
                "stamp 0.24"
            ]
        );
    }

    #[test]
    fn pcie_mode_two_stages_blobs_with_a_copy_kernel_between_wait_b_and_the_pcie_group() {
        let mut o = Trace::default();
        let mut p = WindowPolicy::mode17();
        p.pcie_mode = 2;
        record_window(&mut o, &p, 3, 1, false).unwrap();
        let b = index_of(&o.log, "waitB 1");
        assert!(o.log[b + 1].starts_with("stage 0"));
        let none = record(3, 1, false);
        assert!(!none.iter().any(|s| s.starts_with("stage")));
    }

    #[test]
    fn layer_one_pending_write_is_replaced_by_the_ple_block_only_when_ple_is_on() {
        let with = record(2, 1, true);
        let l1 = index_of(&with, "stamp 1.0");
        assert_eq!(with[l1 + 1], "ple 0..2g0");
        assert_eq!(with[l1 + 2], "hc 1 Attention apply=false 0..2g0");
        let without = record(2, 1, false);
        let l1 = index_of(&without, "stamp 1.0");
        assert_eq!(without[l1 + 1], "hc 1 Attention apply=true 0..2g0");
        assert_eq!(without.iter().filter(|s| s.starts_with("ple")).count(), 0);
        assert_eq!(with.iter().filter(|s| s.starts_with("ple")).count(), 1, "PLE runs once, at layer 1");
    }

    #[test]
    fn last_layer_writes_the_residual_and_the_window_ends_with_the_head() {
        let log = record(3, 1, false);
        let n = log.len();
        assert_eq!(&log[n - 5..], ["stamp 47.24", "final 0..3g0", "stamp 48.0", "head 3", "stamp 48.1"]);
        assert_eq!(log.iter().filter(|s| s.starts_with("final")).count(), 1);
    }

    #[test]
    fn split_window_stamps_group_zero_only_and_interleaves_cpu_with_gpu_work() {
        let log = record(5, 2, false);
        // pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B)
        let order = [
            "hc 0 Attention apply=false 0..3g0",
            "hc 0 Attention apply=false 3..5g1",
            "waitA 1 0..3g0",
            "hc 1 Attention apply=true 0..3g0",
            "waitA 2 3..5g1",
            "hc 1 Attention apply=true 3..5g1",
        ];
        let mut at = 0;
        for want in order {
            let found = log[at..].iter().position(|s| s == want).unwrap_or_else(|| panic!("{want} not after {at}"));
            at += found + 1;
        }
        // profile stamps come from group 0 only
        let stamps0 = log.iter().filter(|s| s.starts_with("stamp 5.")).count();
        let g1_lines: Vec<&String> = log.iter().filter(|s| s.ends_with("g1")).collect();
        assert!(stamps0 > 0 && !g1_lines.iter().any(|s| s.starts_with("stamp")));
        // the doorbell of each group is its own rows
        assert!(log.contains(&"doorbell 0..3g0".to_string()) && log.contains(&"doorbell 3..5g1".to_string()));
        // only group 0 snapshots the index tail (before the first group's append)
        let tails = log.iter().filter(|s| s.starts_with("tail q0")).count();
        assert_eq!(tails, 1);
        let tail = index_of(&log, "tail q0");
        assert!(tail < index_of(&log, "kv q0 3..5g1"), "the snapshot precedes B's append");
        // rings of group B are even
        assert!(log.contains(&"waitA 2 3..5g1".to_string()) && log.contains(&"waitM 96".to_string()));
        // group B of a 2-row window is one row and is not batched
        let two = record(2, 2, false);
        assert!(two.iter().any(|s| s == "router 0 1..2g1 b=false"));
    }

    #[test]
    fn every_ring_is_waited_exactly_three_times_and_in_run_order() {
        for groups in [1usize, 2] {
            let log = record(4, groups, true);
            let a: Vec<u32> = log.iter().filter_map(|s| s.strip_prefix("waitA ")?.split(' ').next()?.parse().ok()).collect();
            assert_eq!(a, (1..=(48 * groups) as u32).collect::<Vec<_>>());
            for flag in ["waitB ", "waitM "] {
                let v: Vec<u32> = log.iter().filter_map(|s| s.strip_prefix(flag)?.parse().ok()).collect();
                assert_eq!(v, a);
            }
            // exactly one doorbell per (layer, group): the host loop expects the same count
            assert_eq!(log.iter().filter(|s| s.starts_with("doorbell")).count(), 48 * groups);
        }
    }

    #[test]
    fn a_producer_failure_stops_the_recording_at_that_call() {
        let mut o = Trace { fail_at: Some("router".into()), ..Default::default() };
        let err = record_window(&mut o, &WindowPolicy::mode17(), 2, 1, false).unwrap_err();
        assert_eq!(err, Error::InvalidDriverValue("trace"));
        assert!(o.log.last().unwrap().starts_with("router 0"));
        assert!(!o.log.iter().any(|s| s.starts_with("doorbell")));
    }
}
