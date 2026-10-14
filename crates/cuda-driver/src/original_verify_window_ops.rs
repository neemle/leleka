//! Concrete producer set of the literal Verifier window (child of
//! `original_verify`). It binds the recorder (`window_record`) to the genuine
//! owners that already exist and are capturable:
//!
//! * the verify module (token/step copies, embedding broadcast, ring waits, plan
//!   copy, PCIe blob staging, CPU-row copy, doorbell, GPU stamps),
//! * the retained GDN journal (conv / alpha-beta / recurrence),
//! * the retained QSA journal (tail snapshot and indexer append over the twelve
//!   resident images),
//! * the native embedding rows.
//!
//! Every other Strata call of `record_window` (hc read, q8_1 quantization,
//! native MMVQ projections, QSA norm/RoPE/KV append/scores/resolve/decode
//! attention/gate, router, shared expert, grouped experts, hit add, combine,
//! final residual write, head mixing, PLE) has NO capturable Rust owner yet.
//! Those producers fail closed with a named error instead of substituting
//! prompt-GEMM or per-token arithmetic, so a partially bound window can never be
//! recorded, replayed or relabelled complete. `UNBOUND_PRODUCERS` is the
//! authoritative list of what is still missing.
use super::*;
use super::window_plan::{PlanLayout, WINDOW_LAYERS, staging_blobs_per_group};
use super::window_record::{
    ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowOps, WindowPolicy, record_window,
};
use super::kernels::{AssetSpec, Launch};
use super::proj::{self, OriginalVerifyProjBinding};
use super::window_plan::{gdn_index, qsa_index};
use crate::{OriginalNativeEmbedRows, OriginalNativeHeadGraphResources};

/// Producers with no genuine capturable owner in this tree, by recorder method.
pub const UNBOUND_PRODUCERS: &[&str] = &[
    "ple_layer1",
    "hc_read",
    "qsa_index_k",
    "qsa_k_norm_rope",
    "qsa_kv_append",
    "qsa_q_path",
    "qsa_index_q_path",
    "qsa_block_scores_topk",
    "qsa_kv_resolve",
    "qsa_decode_attention",
    "qsa_gate",
    "router",
    "shared_expert",
    "quantize_expert_input",
    "expert_groups",
    "hit_add",
    "combine",
    "final_write",
    "head",
];

/// Per-layer routed-expert blob sizes (`expert_layout().blob_bytes(l)`): the
/// PCIe share staged by a copy kernel moves whole blobs. Retained for the
/// graphs' lifetime with the expert source that defines them.
#[derive(Clone, Debug)]
pub struct OriginalVerifyExpertLayout {
    blob_bytes: [usize; WINDOW_LAYERS],
}
impl OriginalVerifyExpertLayout {
    pub fn new(blob_bytes: [usize; WINDOW_LAYERS], max_blob: usize) -> Result<Self> {
        if blob_bytes.iter().any(|&b| b == 0 || b % 16 != 0 || b > max_blob) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { blob_bytes })
    }
    pub fn blob_bytes(&self, layer: usize) -> Result<usize> {
        self.blob_bytes.get(layer).copied().ok_or(Error::InvalidQwenShape)
    }
}

/// The all-owner aggregate of one captured window graph: the GDN journal, the
/// twelve QSA images and the head rows (`OriginalVerifyResources`), plus the
/// graph-referenced embedding rows and the expert blob layout. A graph cannot
/// pair owners of different contexts.
pub struct OriginalVerifyWindowResources<'a, 'ctx> {
    base: OriginalVerifyResources<'a, 'ctx>,
    embed: OriginalNativeEmbedRows<'ctx>,
    experts: OriginalVerifyExpertLayout,
    rows: usize,
    /// Native MMVQ projection matrices of the 36 GDN and 12 QSA layers (attached by the model adapter).
    proj: Option<OriginalVerifyProjBinding<'a, 'ctx>>,
}
impl<'a, 'ctx> OriginalVerifyWindowResources<'a, 'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        base: OriginalVerifyResources<'a, 'ctx>,
        embed: OriginalNativeEmbedRows<'ctx>,
        experts: OriginalVerifyExpertLayout,
        rows: usize,
    ) -> Result<Self> {
        base.validate_context(context)?;
        embed.validate_context(context)?;
        if !(1..=8).contains(&rows) || base.head.rows() != rows {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { base, embed, experts, rows, proj: None })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Attach the GDN/QSA native projection matrices (`quantize_q8_1` + `mmvq` producers).
    pub fn with_projections(mut self, proj: OriginalVerifyProjBinding<'a, 'ctx>) -> Result<Self> {
        let context = self.base.journal.context();
        for i in 0..36 {
            proj.gdn_addrs(context, &self.base.journal.geometry(), i)?;
        }
        for i in 0..12 {
            proj.qsa_addrs(context, &self.base.journal.geometry(), i)?;
        }
        self.proj = Some(proj);
        Ok(self)
    }
    /// Every sealed asset the attached producers may launch from. Loaded once, BEFORE capture
    /// (module loading is not capturable); a missing/unsealed asset fails closed by name.
    fn required_assets(&self) -> Vec<&'static AssetSpec> {
        let mut assets: Vec<&'static AssetSpec> = Vec::new();
        if let Some(proj) = &self.proj {
            assets.extend(proj.assets());
        }
        assets
    }
    fn prepare(&self) -> Result<()> {
        self.base.journal.ensure_window_assets(&self.required_assets())
    }
}
impl resources::Sealed for OriginalVerifyWindowResources<'_, '_> {}
impl OriginalGraphResources for OriginalVerifyWindowResources<'_, '_> {
    fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        self.base.validate_context(context)?;
        self.embed.validate_context(context)
    }
}
impl<'ctx> OriginalVerifyGraphResources<'ctx> for OriginalVerifyWindowResources<'_, 'ctx> {
    fn verifier_qsa(&self) -> &crate::OriginalVerifyQsaJournal<'_, 'ctx> {
        self.base.verifier_qsa()
    }
    fn verifier_journal(&self) -> &OriginalVerifyGdnJournal<'_, 'ctx> {
        self.base.verifier_journal()
    }
}
impl<'ctx> OriginalNativeHeadGraphResources<'ctx> for OriginalVerifyWindowResources<'_, 'ctx> {
    fn native_head_rows(&self) -> Result<&crate::OriginalNativeHeadRows<'ctx>> {
        self.base.native_head_rows()
    }
    fn native_head_rows_mut(&mut self) -> Result<&mut crate::OriginalNativeHeadRows<'ctx>> {
        self.base.native_head_rows_mut()
    }
}

macro_rules! unbound {
    ($name:literal) => {
        Err(Error::InvalidDriverValue(concat!("Original verifier producer unbound: ", $name)))
    };
}

/// The recorder's producer set over one graph's capture stream and resources.
pub(crate) struct OriginalVerifyWindowOps<'c, 's, 'a, 'ctx> {
    capture: &'c mut OriginalCapture<'s, 'ctx>,
    resources: &'c mut OriginalVerifyWindowResources<'a, 'ctx>,
    t: usize,
    groups: usize,
    policy: WindowPolicy,
}
impl<'a, 'ctx> OriginalVerifyWindowOps<'_, '_, 'a, 'ctx> {
    fn geometry(&self) -> OriginalVerifyGeometry {
        self.resources.base.journal.geometry()
    }
    fn plan(&self) -> PlanLayout {
        let g = self.geometry();
        PlanLayout::new(g.max_t * g.k)
    }
    /// Byte offset of one group's device plan copy inside the "plan" span.
    fn plan_group_offset(&self, group: usize) -> usize {
        group * self.plan().device_stride() * 4
    }
    fn journal(&self) -> &OriginalVerifyGdnJournal<'a, 'ctx> {
        &self.resources.base.journal
    }
    fn submit(&mut self, commands: Vec<Command>) -> Result<()> {
        self.resources.base.journal.submit(self.capture, commands)
    }
    /// Record planned launches of any sealed asset on the capture stream, in order.
    fn launch(&mut self, launches: Vec<Launch>) -> Result<()> {
        self.resources.base.journal.submit_launches(self.capture, launches)
    }
    fn projections(&self) -> Result<&OriginalVerifyProjBinding<'a, 'ctx>> {
        self.resources
            .proj
            .as_ref()
            .ok_or(Error::InvalidDriverValue("Original verifier producer unbound: mmvq: projection weights not attached"))
    }
    /// Address of a word inside the group's device plan block (`words` int32 units).
    fn plan_word(&self, group: usize, word: usize) -> Result<u64> {
        let layout = self.plan();
        if group >= self.groups || word >= layout.words {
            return Err(Error::InvalidQwenShape);
        }
        self.journal().address("plan", self.plan_group_offset(group) + word * 4, 4)
    }
    fn mapped_flag(&self, index: usize) -> Result<u64> {
        self.journal().physical.mapped_address(index, 0, 4)
    }
    fn wait_flag(&mut self, flag: usize, ring: u32) -> Result<()> {
        let address = self.mapped_flag(flag)?;
        self.submit(vec![command(
            "verify_wait_flag_ge_kernel",
            [1, 1, 1],
            [1, 1, 1],
            vec![Arg::Address(address), Arg::I32(ring as i32)],
        )?])
    }
}

impl WindowOps for OriginalVerifyWindowOps<'_, '_, '_, '_> {
    fn embed(&mut self) -> Result<()> {
        let g = self.geometry();
        let t = self.t;
        let tokens = handle(self.resources.embed.tokens_mut()?)?.qwen_address();
        let source = self.journal().address("tok", 0, t * 4)?;
        // The embedding rows read their own staged token bank; the verifier's staged tokens are
        // copied (device to device, in capture order) into it before the gather.
        self.submit(vec![command(
            "verify_copy_i32_from_mapped_kernel",
            [1, 1, 1],
            [128, 1, 1],
            vec![Arg::Address(tokens), Arg::Address(source), Arg::I32(t as i32)],
        )?])?;
        self.resources.embed.capture(self.capture)?;
        let embedded = handle(self.resources.embed.output_device()?)?.qwen_address();
        let residual = self.journal().address("R", 0, t * g.hc * g.n * 4)?;
        self.submit(vec![command(
            "verify_broadcast_streams_kernel",
            [(g.n * g.hc).div_ceil(256) as u32, t as u32, 1],
            [256, 1, 1],
            vec![Arg::Address(embedded), Arg::Address(residual), Arg::I64(g.n as i64), Arg::I32(g.hc as i32)],
        )?])
    }
    fn stamp(&mut self, layer: usize, stage: usize) -> Result<()> {
        self.resources.base.journal.capture_stamp(self.capture, layer, stage)
    }
    fn ple_layer1(&mut self, _: Rows) -> Result<()> {
        unbound!("ple_layer1")
    }
    fn hc_read(&mut self, _: usize, _: HcHalf, _: bool, _: Rows) -> Result<()> {
        unbound!("hc_read")
    }
    fn quantize_q8_1(&mut self, _layer: usize, source: QuantSource, rows: Rows) -> Result<()> {
        let geometry = self.geometry();
        let launch = proj::plan_window_quantize(&self.resources.base.journal, &geometry, source, rows)?;
        self.launch(vec![launch])
    }
    fn mmvq(&mut self, layer: usize, projection: Projection, rows: Rows) -> Result<()> {
        let geometry = self.geometry();
        let context = self.resources.base.journal.context();
        let binding = self.projections()?;
        let weight = match projection {
            Projection::GdnQkv | Projection::GdnGate | Projection::GdnOut => {
                let g = gdn_index(layer).ok_or(Error::InvalidQwenShape)?;
                binding.gdn_addrs(context, &geometry, g)?.get(projection)?
            }
            Projection::QsaK | Projection::QsaV | Projection::QsaQ | Projection::QsaOut => {
                let q = qsa_index(layer).ok_or(Error::InvalidQwenShape)?;
                binding.qsa_addrs(context, &geometry, q)?.get(projection)?
            }
        };
        let launch = proj::plan_window_mmvq(
            &self.resources.base.journal,
            &geometry,
            layer,
            projection,
            &weight,
            rows,
            self.policy.dispatch,
        )?;
        self.launch(vec![launch])
    }
    fn gdn_conv(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::Conv, self.capture, layer, rows.begin, rows.end)
    }
    fn gdn_alpha_beta(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::AlphaBeta, self.capture, layer, rows.begin, rows.end)
    }
    fn gdn_recurrence(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::Recurrence, self.capture, layer, rows.begin, rows.end)
    }
    fn qsa_index_k(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("qsa_index_k")
    }
    fn qsa_k_norm_rope(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("qsa_k_norm_rope")
    }
    fn qsa_tail_snapshot(&mut self, layer: usize) -> Result<()> {
        let base = &self.resources.base;
        base.qsa.capture_tail_snapshot(&base.journal, self.capture, layer)
    }
    fn qsa_kv_append(&mut self, _: usize, _: Rows) -> Result<()> {
        unbound!("qsa_kv_append")
    }
    fn qsa_indexer_append(&mut self, layer: usize, rows: Rows) -> Result<()> {
        let base = &self.resources.base;
        base.qsa.capture_append_rows(&base.journal, self.capture, layer, rows.begin, rows.end)
    }
    fn qsa_q_path(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("qsa_q_path")
    }
    fn qsa_index_q_path(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("qsa_index_q_path")
    }
    fn qsa_block_scores_topk(&mut self, _: usize, _: Rows) -> Result<()> {
        unbound!("qsa_block_scores_topk")
    }
    fn qsa_kv_resolve(&mut self, _: usize, _: Rows) -> Result<()> {
        unbound!("qsa_kv_resolve")
    }
    fn qsa_decode_attention(&mut self, _: usize, _: Rows) -> Result<()> {
        unbound!("qsa_decode_attention")
    }
    fn qsa_gate(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("qsa_gate")
    }
    fn router(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("router")
    }
    fn doorbell(&mut self, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_doorbell(self.capture, rows.begin, rows.end)
    }
    fn shared_expert(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("shared_expert")
    }
    fn quantize_expert_input(&mut self, _: usize, _: Rows) -> Result<()> {
        unbound!("quantize_expert_input")
    }
    fn wait_plan(&mut self, ring: u32, rows: Rows) -> Result<()> {
        self.wait_flag(11, ring)?;
        // The pool's GPU plan, copied from mapped host memory into this group's device block.
        let layout = self.plan();
        let device = self.journal().address("plan", self.plan_group_offset(rows.group), layout.words * 4)?;
        let mapped = self.journal().physical.mapped_address(14, rows.group * layout.mapped_stride() * 4, layout.words * 4)?;
        self.submit(vec![command(
            "verify_copy_i32_from_mapped_kernel",
            [1, 1, 1],
            [128, 1, 1],
            vec![Arg::Address(device), Arg::Address(mapped), Arg::I32(layout.words as i32)],
        )?])
    }
    fn expert_groups(&mut self, _: usize, _: Rows, _: ExpertTier) -> Result<()> {
        unbound!("expert_groups")
    }
    fn wait_copies(&mut self, ring: u32) -> Result<()> {
        self.wait_flag(12, ring)
    }
    fn pcie_stage(&mut self, layer: usize, rows: Rows) -> Result<()> {
        let g = self.geometry();
        let layout = self.plan();
        let blob = self.resources.experts.blob_bytes(layer)?;
        let per = staging_blobs_per_group(self.groups);
        let stage_offset = rows.group * per * g.max_expert_blob;
        let stage = self.journal().address("staging", stage_offset, per * g.max_expert_blob)?;
        let source = self.plan_word(rows.group, layout.ptr2)?;
        let count = self.plan_word(rows.group, layout.counts + 2)?;
        self.submit(vec![
            command(
                "verify_fetch_blobs_kernel",
                [48 * 8, 1, 1],
                [256, 1, 1],
                vec![Arg::Address(source), Arg::Address(count), Arg::Address(stage), Arg::I64((blob / 16) as i64)],
            )?,
            command(
                "verify_rebase_ptrs_kernel",
                [1, 1, 1],
                [128, 1, 1],
                vec![Arg::Address(source), Arg::Address(count), Arg::U64(stage), Arg::I64(blob as i64)],
            )?,
        ])
    }
    fn wait_cpu(&mut self, ring: u32) -> Result<()> {
        self.wait_flag(10, ring)
    }
    fn copy_cpu_rows(&mut self, rows: Rows, only_cpu_hits: bool) -> Result<()> {
        let g = self.geometry();
        let n = rows.len();
        let first = rows.begin * g.k * g.n * 4;
        let bytes = n * g.k * g.n * 4;
        let parts = self.journal().address("parts", first, bytes)?;
        let mapped = self.journal().physical.mapped_address(13, first, bytes)?;
        let command = if only_cpu_hits {
            let layout = self.plan();
            command(
                "verify_copy_rows_from_mapped_kernel",
                [(n * g.k) as u32, 1, 1],
                [128, 1, 1],
                vec![
                    Arg::Address(parts),
                    Arg::Address(mapped),
                    Arg::I64((g.n / 4) as i64),
                    Arg::Address(self.plan_word(rows.group, layout.dst)?),
                    Arg::Address(self.plan_word(rows.group, layout.counts + 1)?),
                ],
            )?
        } else {
            let n4 = bytes / 16;
            command(
                "verify_copy_from_mapped_kernel",
                [n4.div_ceil(256).min(64) as u32, 1, 1],
                [256, 1, 1],
                vec![Arg::Address(parts), Arg::Address(mapped), Arg::I64(n4 as i64)],
            )?
        };
        self.submit(vec![command])
    }
    fn hit_add(&mut self, _: Rows) -> Result<()> {
        unbound!("hit_add")
    }
    fn combine(&mut self, _: usize, _: Rows, _: bool) -> Result<()> {
        unbound!("combine")
    }
    fn final_write(&mut self, _: Rows) -> Result<()> {
        unbound!("final_write")
    }
    fn head(&mut self, _: usize) -> Result<()> {
        unbound!("head")
    }
}

impl<'a, 'ctx> OriginalVerifier<'ctx, OriginalVerifyWindowResources<'a, 'ctx>> {
    /// Record the T-token window graph for `t` (split windows use two groups).
    /// `resources` is this graph's own aggregate (its head rows hold `t` rows).
    pub fn record_literal_window(
        &mut self,
        t: usize,
        resources: OriginalVerifyWindowResources<'a, 'ctx>,
        policy: WindowPolicy,
    ) -> Result<()> {
        policy.validate_selected()?;
        if resources.rows() != t {
            return Err(Error::InvalidQwenShape);
        }
        let ple = resources.verifier_journal().has_ple();
        // Sealed modules load before capture begins (cuModuleLoadData is not a capturable call).
        resources.prepare()?;
        self.record_window(t, resources, |capture, resources, groups| {
            // The recorder re-validates the shape; the groups come from `set_split`.
            let mut ops = OriginalVerifyWindowOps { capture, resources, t, groups, policy };
            record_window(&mut ops, &policy, t, groups, ple)
        })
    }
    /// Record every T = 1..=max_t window graph and the real accepted-prefix commit
    /// graph, in Original's order, BEFORE the first `run`. `window(t)` supplies each
    /// graph's aggregate. All-or-nothing: the first unbound producer or admission
    /// failure returns its error and `run` stays refused (`commit` is absent).
    pub fn record_all(
        &mut self,
        policy: WindowPolicy,
        mut window: impl FnMut(usize) -> Result<OriginalVerifyWindowResources<'a, 'ctx>>,
        commit: OriginalVerifyWindowResources<'a, 'ctx>,
    ) -> Result<()> {
        policy.validate_selected()?;
        let max_t = self.bank()?.geometry().max_t;
        for t in 1..=max_t {
            self.record_literal_window(t, window(t)?, policy)?;
        }
        // The K/V half of a verifier commit is host publication of the mapped journal; the commit
        // graph itself is GDN layer replay + QSA tail restore + re-append (+ PLE history).
        self.record_commit(commit, |_, _, _| Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_layout_requires_whole_16_byte_blobs_within_the_staging_bound() {
        assert!(OriginalVerifyExpertLayout::new([1 << 20; WINDOW_LAYERS], 4 << 20).is_ok());
        assert!(OriginalVerifyExpertLayout::new([1 << 20; WINDOW_LAYERS], 1 << 19).is_err());
        let mut odd = [1 << 20; WINDOW_LAYERS];
        odd[7] = (1 << 20) + 8;
        assert!(OriginalVerifyExpertLayout::new(odd, 4 << 20).is_err());
        let mut zero = [1 << 20; WINDOW_LAYERS];
        zero[0] = 0;
        assert!(OriginalVerifyExpertLayout::new(zero, 4 << 20).is_err());
        assert_eq!(OriginalVerifyExpertLayout::new([32; WINDOW_LAYERS], 64).unwrap().blob_bytes(47), Ok(32));
        assert!(OriginalVerifyExpertLayout::new([32; WINDOW_LAYERS], 64).unwrap().blob_bytes(48).is_err());
    }

    #[test]
    fn unbound_producers_are_listed_once_and_fail_closed_with_their_name() {
        let mut seen = std::collections::BTreeSet::new();
        for name in UNBOUND_PRODUCERS {
            assert!(seen.insert(*name), "{name} listed twice");
        }
        let error: Result<()> = unbound!("router");
        assert_eq!(error, Err(Error::InvalidDriverValue("Original verifier producer unbound: router")));
        // the bound producers (journals, verify module, embedding) are not on the list
        for bound in ["embed", "stamp", "quantize_q8_1", "mmvq", "gdn_conv", "gdn_alpha_beta", "gdn_recurrence", "qsa_tail_snapshot",
            "qsa_indexer_append", "doorbell", "wait_plan", "wait_copies", "pcie_stage", "wait_cpu", "copy_cpu_rows"] {
            assert!(!UNBOUND_PRODUCERS.contains(&bound), "{bound}");
        }
    }
}
