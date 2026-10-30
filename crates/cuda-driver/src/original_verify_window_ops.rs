//! Concrete producer set of the literal Verifier window (child of
//! `original_verify`). It binds the recorder (`window_record`) to the genuine
//! owners and sealed kernels, producer by producer:
//!
//! * the verify module (token/step copies, embedding broadcast, ring waits, plan
//!   copy, PCIe blob staging, CPU-row copy, doorbell, GPU stamps),
//! * the retained GDN journal (conv / alpha-beta / recurrence) and QSA journal
//!   (tail snapshot and indexer append over the twelve resident images),
//! * the native embedding rows and the native head rows (`capture_head_greedy`),
//! * `Planner` (`original_verify_window_planner.rs`), which plans every other
//!   Strata call of `record_window` as launches of SEALED PTX assets: hc read,
//!   q8_1 quantization and native MMVQ projections (`proj`), QSA K/V append, norm/RoPE,
//!   scores/top-k, KV resolve, decode attention and gate (`qsa`), router, shared expert,
//!   routed expert groups, hit add and combine (`moe`), final residual write, head
//!   mixing and PLE layer 1 (`gr`).
//!
//! Nothing here substitutes prompt-GEMM or per-token arithmetic. What cannot run is
//! refused by name: a family whose weights are not attached refuses with
//! `Original verifier producer unbound: <producer>: ... not attached`, a producer
//! whose policy variant has no genuine kernel refuses with `... producer unavailable:
//! <producer>: <why>`, and a kernel asset that is not sealed refuses the whole window
//! BEFORE capture with `... asset unsealed: <file> (<what>)` (`unsealed_window_assets`
//! lists them). A partially bound window can therefore never be recorded or replayed.
use super::*;
use super::gr::{self, GrConfig, OriginalVerifyGrBinding};
use super::kernels::{A, AssetSpec, Launch};
use super::chain;
use super::sm120;
use super::window_plan::gdn_index;
use super::moe::{self, MoeLayerAddrs, OriginalVerifyExpertFormats, OriginalVerifyMoeBinding};
use super::planner::{Planner, WindowWeights};
use super::proj::{self, GdnProjectionAddrs, OriginalVerifyProjBinding, QsaProjectionAddrs};
use super::qsa::{self, OriginalVerifyQsaBinding, OriginalVerifyQsaKvBinding, QsaLayerAddrs, QsaRope};
use super::window_plan::{PlanLayout, WINDOW_LAYERS, staging_blobs_per_group};
use super::window_record::{
    ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowOps, WindowPolicy, record_window,
};
use crate::{OriginalNativeEmbedRows, OriginalNativeHeadGraphResources};

/// Producers with no genuine capturable owner in this tree: none. Every `WindowOps` call is bound; what is
/// unavailable at run time is reported by `unsealed_window_assets` and by the per-producer refusals above.
pub const UNBOUND_PRODUCERS: &[&str] = &[];

/// Every kernel asset a window can launch from (all families), regardless of what is attached.
pub(super) fn all_window_assets() -> Vec<&'static AssetSpec> {
    let mut all = Vec::new();
    all.extend(proj::mmvq_assets());
    for family in [gr::assets(), qsa::assets(), qsa::cluster_assets(&qsa::OriginalVerifyQsaPolicy { cluster_topk: true, ..qsa::OriginalVerifyQsaPolicy::mode17() }), moe::assets()] {
        for spec in family {
            if !all.iter().any(|a: &&AssetSpec| std::ptr::eq(*a, spec)) {
                all.push(spec);
            }
        }
    }
    all
}
/// The kernel assets that are placeholders or fail their SHA-256 pin (none while every window PTX is the one
/// sealed with nvcc 13.2.86 on 2026-10-15): a window cannot be recorded while any is listed
/// (`scripts/build-original-verify-ptx.sh`, `docs/cuda-seal-plan-additions-window.json`).
pub fn unsealed_window_assets() -> Vec<&'static str> {
    unsealed_keys(all_window_assets())
}

/// The distinct module keys, in order, of the specs that are not sealed.
fn unsealed_keys(specs: impl IntoIterator<Item = &'static AssetSpec>) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for spec in specs {
        if spec.sealed().is_err() && !out.contains(&spec.key()) {
            out.push(spec.key());
        }
    }
    out
}

/// Per-layer routed-expert blob sizes (`expert_layout().blob_bytes(l)`): the
/// PCIe share staged by a copy kernel moves whole blobs. Retained for the
/// graphs' lifetime with the expert source that defines them.
#[derive(Clone, Debug)]
pub struct OriginalVerifyExpertLayout {
    blob_bytes: [usize; WINDOW_LAYERS],
    /// Gate, up and down bytes of one expert per layer (the three registered spans the PCIe copy kernel reads).
    role_bytes: Option<[[usize; 3]; WINDOW_LAYERS]>,
}
impl OriginalVerifyExpertLayout {
    pub fn new(blob_bytes: [usize; WINDOW_LAYERS], max_blob: usize) -> Result<Self> {
        if blob_bytes.iter().any(|&b| b == 0 || b % 16 != 0 || b > max_blob) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { blob_bytes, role_bytes: None })
    }
    /// The per-layer gate/up/down span lengths of the port's three-span source: each a whole number of 16-byte
    /// words, together exactly the layer's blob (the staging slot the PCIe copy fills).
    pub fn with_role_bytes(mut self, role_bytes: [[usize; 3]; WINDOW_LAYERS]) -> Result<Self> {
        for (layer, roles) in role_bytes.iter().enumerate() {
            if roles.iter().any(|&b| b == 0 || b % 16 != 0) || roles.iter().sum::<usize>() != self.blob_bytes[layer] {
                return Err(Error::InvalidQwenShape);
            }
        }
        self.role_bytes = Some(role_bytes);
        Ok(self)
    }
    pub fn blob_bytes(&self, layer: usize) -> Result<usize> {
        self.blob_bytes.get(layer).copied().ok_or(Error::InvalidQwenShape)
    }
    pub fn role_bytes(&self, layer: usize) -> Result<[usize; 3]> {
        self.role_bytes
            .as_ref()
            .ok_or(Error::InvalidDriverValue("Original verifier producer unbound: pcie_stage: expert span sizes not attached"))?
            .get(layer)
            .copied()
            .ok_or(Error::InvalidQwenShape)
    }
}

/// The all-owner aggregate of one captured window graph: the GDN journal, the
/// twelve QSA images and the head rows (`OriginalVerifyResources`), plus the
/// graph-referenced embedding rows and the expert blob layout, and the weight
/// bindings of every producer family. A graph cannot pair owners of different contexts.
pub struct OriginalVerifyWindowResources<'a, 'ctx> {
    base: OriginalVerifyResources<'a, 'ctx>,
    embed: OriginalNativeEmbedRows<'ctx>,
    experts: OriginalVerifyExpertLayout,
    rows: usize,
    /// Native MMVQ projection matrices of the 36 GDN and 12 QSA layers (attached by the model adapter).
    proj: Option<OriginalVerifyProjBinding<'a, 'ctx>>,
    /// hc weights of the 48 layers, the final mixer and the optional PLE block.
    gr: Option<OriginalVerifyGrBinding<'a, 'ctx>>,
    /// QSA norms and indexer projections of the 12 QSA layers.
    qsa: Option<OriginalVerifyQsaBinding<'a, 'ctx>>,
    /// Router, shared experts and routed expert formats of the 48 layers.
    moe: Option<OriginalVerifyMoeBinding<'a, 'ctx>>,
    /// The per-card fused-GR decisions, read once by `prepare`.
    gr_cfg: Option<GrConfig>,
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
        Ok(Self { base, embed, experts, rows, proj: None, gr: None, qsa: None, moe: None, gr_cfg: None })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Attach the GDN/QSA native projection matrices (`quantize_q8_1` + `mmvq` producers).
    pub fn with_projections(mut self, proj: OriginalVerifyProjBinding<'a, 'ctx>) -> Result<Self> {
        let context = self.base.journal.context();
        let geometry = self.base.journal.geometry();
        for i in 0..36 {
            proj.gdn_addrs(context, &geometry, i)?;
        }
        for i in 0..12 {
            proj.qsa_addrs(context, &geometry, i)?;
        }
        self.proj = Some(proj);
        Ok(self)
    }
    /// Attach the hyper-connection weights (`hc_read`, `final_write`, `head`, and `ple_layer1` with PLE).
    /// The PLE binding must match the journal: present exactly when the window carries a PLE history, and
    /// the SAME history buffer the journal snapshots.
    pub fn with_gr(mut self, gr: OriginalVerifyGrBinding<'a, 'ctx>) -> Result<Self> {
        let journal = &self.base.journal;
        if gr.has_ple() != journal.has_ple() {
            return Err(Error::InvalidQwenShape);
        }
        if gr.has_ple() && Some(gr.ple_addrs()?.history) != journal.ple_history_address()? {
            return Err(Error::OutputAliasesInput);
        }
        self.gr = Some(gr);
        Ok(self)
    }
    /// Attach the QSA layer weights (norms, indexer projections).
    pub fn with_qsa(mut self, qsa: OriginalVerifyQsaBinding<'a, 'ctx>) -> Result<Self> {
        qsa.validate_context(self.base.journal.context())?;
        for q in 0..12 {
            OriginalVerifyQsaKvBinding::from_journal(&self.base.qsa, q)?.validate(&self.base.journal.geometry())?;
        }
        self.qsa = Some(qsa);
        Ok(self)
    }
    /// Attach the router / shared-expert weights and the routed experts' formats. The formats' blob sizes must
    /// equal the expert layout this graph stages PCIe blobs with.
    pub fn with_moe(mut self, moe: OriginalVerifyMoeBinding<'a, 'ctx>) -> Result<Self> {
        moe.validate_context(self.base.journal.context())?;
        for layer in 0..WINDOW_LAYERS {
            if moe.formats().blob_bytes(layer)? != self.experts.blob_bytes(layer)? {
                return Err(Error::InvalidQwenShape);
            }
        }
        self.moe = Some(moe);
        Ok(self)
    }
    /// Every sealed asset the attached producers may launch from. Loaded once, BEFORE capture
    /// (module loading is not capturable); a missing/unsealed asset fails closed by name.
    fn required_assets(&self, policy: &WindowPolicy) -> Vec<&'static AssetSpec> {
        let mut assets: Vec<&'static AssetSpec> = Vec::new();
        if let Some(proj) = &self.proj {
            assets.extend(proj.assets());
        }
        if self.gr.is_some() {
            assets.extend(gr::assets());
        }
        if self.qsa.is_some() {
            assets.extend(qsa::assets());
            assets.extend(qsa::cluster_assets(&policy.qsa));
            assets.extend(qsa::daily_assets(&policy.qsa));
        }
        if self.moe.is_some() {
            assets.extend(moe::assets());
            if policy.gu_swiglu {
                assets.push(&sm120::GU_SWIGLU);
            }
        }
        assets.extend(chain::assets());
        assets
    }
    /// Pre-capture work: load the sealed modules, read the card's fused-GR decisions, raise the dynamic
    /// shared-memory limits Original raises once. Any failure leaves the window unrecorded.
    fn prepare(&mut self, policy: &WindowPolicy) -> Result<()> {
        self.base.journal.ensure_window_assets(&self.required_assets(policy))?;
        let cfg = GrConfig::query(&self.base.journal, policy.gr_variant, policy.native_mmvf)?;
        let mut attributes = Vec::new();
        if self.gr.is_some() {
            attributes.extend(gr::shared_attributes(&cfg));
        }
        if self.qsa.is_some() {
            attributes.extend(qsa::shared_attributes(&policy.qsa, &self.base.journal.geometry()));
        }
        if self.moe.is_some() {
            attributes.extend(moe::shared_attributes(&Planner::moe_knobs_of(policy)));
        }
        self.base.journal.configure_window_shared(&attributes)?;
        self.gr_cfg = Some(cfg);
        Ok(())
    }
}
macro_rules! unattached {
    ($producer:literal, $what:literal) => {
        Error::InvalidDriverValue(concat!("Original verifier producer unbound: ", $producer, ": ", $what, " not attached"))
    };
}
impl WindowWeights for OriginalVerifyWindowResources<'_, '_> {
    fn gdn_projections(&self, gdn: usize) -> Result<GdnProjectionAddrs> {
        let p = self.proj.as_ref().ok_or(unattached!("mmvq", "projection weights"))?;
        p.gdn_addrs(self.base.journal.context(), &self.base.journal.geometry(), gdn)
    }
    fn qsa_projections(&self, q: usize) -> Result<QsaProjectionAddrs> {
        let p = self.proj.as_ref().ok_or(unattached!("mmvq", "projection weights"))?;
        p.qsa_addrs(self.base.journal.context(), &self.base.journal.geometry(), q)
    }
    fn hc(&self, layer: usize, half: HcHalf) -> Result<gr::HcAddrs> {
        self.gr.as_ref().ok_or(unattached!("hc_read", "hyper-connection weights"))?.half_addrs(layer, half)
    }
    fn head(&self) -> Result<gr::HeadAddrs> {
        self.gr.as_ref().ok_or(unattached!("head", "output hyper-connection weights"))?.head_addrs()
    }
    fn ple(&self) -> Result<Option<gr::PleAddrs>> {
        let gr = self.gr.as_ref().ok_or(unattached!("ple_layer1", "hyper-connection / PLE weights"))?;
        if gr.has_ple() { gr.ple_addrs().map(Some) } else { Ok(None) }
    }
    fn qsa(&self, q: usize) -> Result<QsaLayerAddrs> {
        let b = self.qsa.as_ref().ok_or(unattached!("qsa", "QSA layer weights"))?;
        let kv = OriginalVerifyQsaKvBinding::from_journal(&self.base.qsa, q)?;
        kv.validate(&self.base.journal.geometry())?;
        Ok(QsaLayerAddrs { weights: b.addrs(q)?, kv })
    }
    fn rope(&self) -> Result<QsaRope> {
        QsaRope::from_rope(&self.base.qsa.rope())
    }
    fn moe(&self, layer: usize) -> Result<MoeLayerAddrs> {
        self.moe.as_ref().ok_or(unattached!("router", "router / shared-expert weights"))?.addrs(layer)
    }
    fn expert_formats(&self) -> Result<&OriginalVerifyExpertFormats> {
        Ok(self.moe.as_ref().ok_or(unattached!("expert_groups", "routed expert formats"))?.formats())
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

/// The recorder's producer set over one graph's capture stream and resources.
pub(crate) struct OriginalVerifyWindowOps<'c, 's, 'a, 'ctx> {
    capture: &'c mut OriginalCapture<'s, 'ctx>,
    resources: &'c mut OriginalVerifyWindowResources<'a, 'ctx>,
    t: usize,
    groups: usize,
    policy: WindowPolicy,
}
impl<'a, 'ctx> OriginalVerifyWindowOps<'_, '_, 'a, 'ctx> {
    /// SIDE_MIXER (upstream `STRATA_SIDE_MIXER=2`, GDN part): the GDN gates and the gate projection run on side streams of the window's graph. Not in a
    /// split window (two row groups), as upstream.
    fn side_gdn(&self) -> bool {
        self.policy.side_mixer && self.groups == 1 && self.capture.has_side()
    }
    /// The branch of one GDN layer. The gates (`gdn_alpha_beta`) read only the mixed activations, the gate projection only their q8_1 blocks; both
    /// are complete before the qkv projection starts, and the qkv projection, the conv and the recurrence's other inputs do not touch their outputs,
    /// so they fork right here and join before the recurrence.
    fn issue_gdn_side(&mut self, layer: usize, rows: Rows) -> Result<()> {
        let g = gdn_index(layer).ok_or(Error::InvalidQwenShape)?;
        self.capture.side_fork(0)?;
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::AlphaBeta, self.capture, g, rows.begin, rows.end)?;
        self.capture.side_end(0)?;
        self.capture.side_fork(1)?;
        self.plan_launch(|p| p.mmvq(layer, Projection::GdnGate, rows))?;
        self.capture.side_end(1)
    }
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
    /// The pure planner over this graph's arena, policy and weight bindings.
    fn planner(&self) -> Result<Planner<'_>> {
        let cfg = self
            .resources
            .gr_cfg
            .ok_or(Error::InvalidDriverValue("Original verifier window: resources were not prepared before capture"))?;
        Ok(Planner::new(&self.resources.base.journal, self.geometry(), self.policy, cfg, &*self.resources))
    }
    /// Plan with the planner, then record the launches.
    fn plan_launch(&mut self, plan: impl FnOnce(&Planner<'_>) -> Result<Vec<Launch>>) -> Result<()> {
        let launches = {
            let planner = self.planner()?;
            plan(&planner)?
        };
        self.launch(launches)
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
    fn ple_layer1(&mut self, rows: Rows) -> Result<()> {
        let per_row = {
            let planner = self.planner()?;
            planner.ple_layer1(rows)?
        };
        // Each row's history snapshot (`copy_from_mapped(hist_snap_ + t*HS, ss.ple.hist, HS)`) follows that row.
        for (row, launches) in per_row {
            self.launch(launches)?;
            self.resources.base.journal.capture_ple_snapshot(self.capture, row)?;
        }
        Ok(())
    }
    fn hc_read(&mut self, layer: usize, half: HcHalf, apply: bool, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.hc_read(layer, half, apply, rows))?;
        let frame = layer * 2 + usize::from(half == HcHalf::Ffn);
        self.resources.base.journal.capture_ladder(self.capture, frame, rows.begin, rows.end)
    }
    fn quantize_q8_1(&mut self, _layer: usize, source: QuantSource, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.quantize_q8_1(source, rows))
    }
    fn mmvq(&mut self, layer: usize, projection: Projection, rows: Rows) -> Result<()> {
        if self.side_gdn() {
            match projection {
                // SIDE_MIXER: the gates and the gate projection of this GDN layer are issued here, beside the qkv projection and the conv
                Projection::GdnQkv => self.issue_gdn_side(layer, rows)?,
                // ... and are not issued again where the literal order has them
                Projection::GdnGate => return Ok(()),
                _ => {}
            }
        }
        self.plan_launch(|p| p.mmvq(layer, projection, rows))
    }
    fn gdn_conv(&mut self, layer: usize, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::Conv, self.capture, layer, rows.begin, rows.end)
    }
    fn gdn_alpha_beta(&mut self, layer: usize, rows: Rows) -> Result<()> {
        if self.side_gdn() {
            return Ok(()); // issued on side stream 0 by `issue_gdn_side`
        }
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::AlphaBeta, self.capture, layer, rows.begin, rows.end)
    }
    fn gdn_recurrence(&mut self, layer: usize, rows: Rows) -> Result<()> {
        if self.side_gdn() {
            // the recurrence reads the gates and the gate projection: the capture stream joins both branches
            self.capture.side_join(0)?;
            self.capture.side_join(1)?;
        }
        self.resources.base.journal.capture_layer_stage(OriginalVerifyGdnStage::Recurrence, self.capture, layer, rows.begin, rows.end)
    }
    fn qsa_index_k(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_index_k(q, rows, batched))
    }
    fn qsa_k_norm_rope(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_k_norm_rope(q, rows, batched))
    }
    fn qsa_tail_snapshot(&mut self, layer: usize) -> Result<()> {
        let base = &self.resources.base;
        base.qsa.capture_tail_snapshot(&base.journal, self.capture, layer)
    }
    fn qsa_kv_append(&mut self, q: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.qsa_kv_append(q, rows))
    }
    fn qsa_indexer_append(&mut self, layer: usize, rows: Rows) -> Result<()> {
        let base = &self.resources.base;
        base.qsa.capture_append_rows(&base.journal, self.capture, layer, rows.begin, rows.end)
    }
    fn qsa_q_path(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_q_path(q, rows, batched))
    }
    fn qsa_index_q_path(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_index_q_path(q, rows, batched))
    }
    fn qsa_block_scores_topk(&mut self, q: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.qsa_block_scores_topk(q, rows))
    }
    fn qsa_kv_resolve(&mut self, q: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.qsa_kv_resolve(q, rows))
    }
    fn qsa_decode_attention(&mut self, q: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.qsa_decode_attention(q, rows))
    }
    fn qsa_gate(&mut self, q: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.qsa_gate(q, rows, batched))
    }
    fn router(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.router(layer, rows, batched))
    }
    fn doorbell(&mut self, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_doorbell(self.capture, rows.begin, rows.end)
    }
    fn shared_expert(&mut self, layer: usize, rows: Rows, dec_batch: bool) -> Result<()> {
        self.plan_launch(|p| p.shared_expert(layer, rows, dec_batch))
    }
    fn quantize_expert_input(&mut self, _layer: usize, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.quantize_expert_input(rows))
    }
    fn wait_plan(&mut self, ring: u32, rows: Rows) -> Result<()> {
        if chain::flags().glue {
            // wait flag A and the plan block copy in one launch (chain_window.cu)
            let layout = self.plan();
            let flag = self.mapped_flag(11)?;
            let device = self.journal().address("plan", self.plan_group_offset(rows.group), layout.words * 4)?;
            let mapped = self.journal().physical.mapped_address(14, rows.group * layout.mapped_stride() * 4, layout.words * 4)?;
            return self.launch(vec![Launch::new(
                &chain::CHAIN,
                chain::E_WAIT_COPY_I32,
                [1, 1, 1],
                [704, 1, 1],
                0,
                vec![A::P(flag), A::I32(ring as i32), A::P(device), A::P(mapped), A::I32(layout.words as i32)],
            )?]);
        }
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
    fn expert_groups(&mut self, layer: usize, rows: Rows, tier: ExpertTier) -> Result<()> {
        self.plan_launch(|p| p.expert_groups(layer, rows, tier))
    }
    fn wait_copies(&mut self, ring: u32) -> Result<()> {
        self.wait_flag(12, ring)
    }
    fn pcie_stage(&mut self, layer: usize, rows: Rows) -> Result<()> {
        // verify.cpp `fetch_blobs` + `rebase_ptrs` over the port's three-span source: `ptr2[3 q + r]` holds the device
        // alias of span r (gate, up, down) of PCIe group q (`publish_gpu_plan`, pcie mode 2); the copy fills staging
        // slot q with gate|up|down exactly as the DMA path does, then `ptr2[q]` is pointed at the slot.
        let g = self.geometry();
        let layout = self.plan();
        let [gate, up, down] = self.resources.experts.role_bytes(layer)?;
        let stride = gate + up + down;
        let per = staging_blobs_per_group(self.groups);
        if stride > g.max_expert_blob || 3 * per > g.max_t * g.k {
            return Err(Error::InvalidQwenShape);
        }
        let stage_offset = rows.group * per * g.max_expert_blob;
        let stage = self.journal().address("staging", stage_offset, per * g.max_expert_blob)?;
        let source = self.plan_word(rows.group, layout.ptr2)?;
        let count = self.plan_word(rows.group, layout.counts + 2)?;
        let words = |bytes: usize| A::I64((bytes / 16) as i64);
        let (spec, entry, grid, block) = match moe::pcie_fast_kernel() {
            Some((entry, grid, block)) => (&moe::PCIE_FAST, entry, grid, block),
            None => (&moe::PCIE, "verify_fetch_spans_kernel", [48 * 8, 1, 1], [256, 1, 1]),
        };
        self.launch(vec![Launch::new(
            spec,
            entry,
            grid,
            block,
            0,
            vec![A::P(source), A::P(count), A::P(stage), words(gate), words(up), words(down)],
        )?])?;
        self.submit(vec![command(
            "verify_rebase_ptrs_kernel",
            [1, 1, 1],
            [128, 1, 1],
            vec![Arg::Address(source), Arg::Address(count), Arg::U64(stage), Arg::I64(stride as i64)],
        )?])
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
        if only_cpu_hits && chain::flags().glue {
            let layout = self.plan();
            let hit_rows = self.plan_word(rows.group, layout.dst)?;
            let count = self.plan_word(rows.group, layout.counts + 1)?;
            return self.launch(vec![Launch::new(
                &chain::CHAIN,
                chain::E_COPY_ROWS,
                [(n * g.k) as u32, 1, 1],
                [128, 1, 1],
                0,
                vec![A::P(parts), A::P(mapped), A::I64((g.n / 4) as i64), A::P(hit_rows), A::P(count)],
            )?]);
        }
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
    fn hit_add(&mut self, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.hit_add(rows))
    }
    fn combine(&mut self, _layer: usize, rows: Rows, batched: bool) -> Result<()> {
        self.plan_launch(|p| p.combine(rows, batched))
    }
    fn final_write(&mut self, rows: Rows) -> Result<()> {
        self.plan_launch(|p| p.final_write(rows))
    }
    fn head(&mut self, rows: usize) -> Result<()> {
        // Per token `lm_head_mix` into the head rows' `mixed` buffer, then the head owner's captured tail:
        // quantize ALL T, native MMVQ ALL T, greedy argmax (`capture_head_greedy`).
        let mixed = handle(self.resources.base.head.mixed_mut()?)?.qwen_address();
        self.plan_launch(|p| p.head_mix(mixed, rows))?;
        self.resources.base.head.capture_head_greedy(self.capture)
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
        // the cluster top-k needs sm_90+ and a sealed module; anything else keeps the Original's qsa_topk_ref
        let mut policy = policy;
        if policy.qsa.cluster_topk {
            let cc = resources.verifier_journal().window_device_attribute(gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
            policy.qsa.cluster_topk = cc >= 9 && qsa::CLUSTER.sealed().is_ok();
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("leleka-serve qsa decode top-k: {} (compute capability {cc})", if policy.qsa.cluster_topk { "thread-block cluster" } else { "qsa_topk_ref (cluster refused)" }));
        }
        // the sm_120 decode switches (original_verify_window_sm120.rs): resolved from the card and the environment, once per recording
        {
            let major = resources.verifier_journal().window_device_attribute(gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = resources.verifier_journal().window_device_attribute(gr::ATTR_COMPUTE_CAPABILITY_MINOR)?;
            let want = sm120::Sm120Switches::from_env(major, minor);
            policy.qsa.attn_daily = (policy.qsa.attn_daily || want.attn_daily) && sm120::ATTN_DAILY.sealed().is_ok();
            policy.gu_swiglu = (policy.gu_swiglu || want.gu_swiglu) && sm120::GU_SWIGLU.sealed().is_ok();
            policy.side_mixer = policy.side_mixer || want.side_mixer;
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("leleka-serve sm120 switches: attn_daily={} gu_swiglu={} side_mixer={} (compute capability {major}.{minor}, requested {want:?})", policy.qsa.attn_daily, policy.gu_swiglu, policy.side_mixer));
        }
        let ple = resources.verifier_journal().has_ple();
        let roles = if policy.pcie_mode == 2 {
            let mut roles = [[0usize; 3]; WINDOW_LAYERS];
            for (layer, r) in roles.iter_mut().enumerate() {
                *r = resources.experts.role_bytes(layer)?;
            }
            Some(roles)
        } else {
            None
        };
        self.set_pcie_mode(policy.pcie_mode, roles)?;
        // Sealed modules load before capture begins (cuModuleLoadData is not a capturable call).
        let mut resources = resources;
        resources.prepare(&policy)?;
        // SIDE_MIXER: this recording's capture creates the two side streams (a split window just leaves them unused)
        crate::original_gpu_schedule::set_side_streams_wanted(policy.side_mixer);
        let recorded = self.record_window(t, resources, |capture, resources, groups| {
            // The recorder re-validates the shape; the groups come from `set_split`.
            let mut ops = OriginalVerifyWindowOps { capture, resources, t, groups, policy };
            record_window(&mut ops, &policy, t, groups, ple)
        });
        crate::original_gpu_schedule::set_side_streams_wanted(false);
        recorded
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
            self.record_literal_window(t, window(t)?, policy).map_err(|e| graph_oom_at(e, t))?;
        }
        // The K/V half of a verifier commit is host publication of the mapped journal; the commit
        // graph itself is GDN layer replay + QSA tail restore + re-append (+ PLE history).
        self.record_commit(commit, |_, _, _| Ok(())).map_err(|e| graph_oom_at(e, 0))
    }
}

/// A graph instantiate that ran out of device memory, named by the graph that did not fit (`window` = its T, 0 = the commit graph).
/// Any other error, and an out-of-memory that came with a cleanup failure (`Multiple`), stays as it is.
pub(crate) fn graph_oom_at(error: Error, window: usize) -> Error {
    if crate::original_gpu_schedule::is_graph_out_of_memory(&error) { Error::GraphOutOfMemory { window } } else { error }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_graph_out_of_memory_is_named_by_the_graph_that_did_not_fit_and_nothing_else_is() {
        let oom = Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 2 };
        assert_eq!(graph_oom_at(oom.clone(), 5), Error::GraphOutOfMemory { window: 5 });
        assert_eq!(graph_oom_at(oom.clone(), 0), Error::GraphOutOfMemory { window: 0 });
        // the upload warm-up is not an instantiate, but it shares the code and is treated the same by the capture
        assert_eq!(
            graph_oom_at(Error::Driver { operation: "cuGraphUpload", code: 2 }, 3),
            Error::GraphOutOfMemory { window: 3 }
        );
        // another code, another call, and an out-of-memory that carries a cleanup failure all stay fatal as they were
        for other in [
            Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 1 },
            Error::Driver { operation: "cuGraphInstantiateWithFlags", code: 700 },
            Error::Driver { operation: "cuStreamEndCapture", code: 2 },
            Error::ContextPoisoned,
            Error::InvalidQwenShape,
            Error::Multiple { primary: Box::new(oom.clone()), secondary: Box::new(Error::ContextPoisoned) },
        ] {
            assert_eq!(graph_oom_at(other.clone(), 4), other);
        }
        assert!(graph_oom_at(oom, 2).to_string().contains("T=2"));
        assert!(Error::GraphOutOfMemory { window: 0 }.to_string().contains("commit"));
    }

    #[test]
    fn every_window_asset_is_sealed_and_a_corrupted_pin_is_reported_by_name() {
        // Sealed with nvcc 13.2.86 on 2026-10-15, so nothing is unsealed and a window may be recorded.
        assert_eq!(unsealed_window_assets(), Vec::<&str>::new());
        let all = all_window_assets();
        assert!(!all.is_empty());
        for spec in &all {
            spec.assert_sealed_and_fail_closed();
        }
        // The two NEW sources (grouped native experts, fast-math QSA gate) are real sealed PTX too.
        for new in [&moe::EXPERTS, &qsa::GATE] {
            assert!(all.iter().any(|a| std::ptr::eq(*a, new)), "{}", new.name);
        }
        // Fail-closed reporting is alive: a one-byte-corrupted copy, a wrong digest and a zero pin of a sealed asset
        // are each reported by module key (once), and the untouched specs stay out of the list.
        let corrupted = moe::EXPERTS.derived(crate::sealed_ptx::test_support::one_byte_corrupted(moe::EXPERTS.ptx), moe::EXPERTS.sha);
        let wrong_digest = qsa::GATE.derived(qsa::GATE.ptx, [7; 32]);
        let zero_pin = gr::assets()[0].derived(gr::assets()[0].ptx, [0; 32]);
        assert_eq!(
            unsealed_keys([corrupted, &qsa::GATE, wrong_digest, zero_pin, corrupted]),
            [corrupted.key(), wrong_digest.key(), zero_pin.key()]
        );
        assert!(unsealed_keys([&moe::EXPERTS, &qsa::GATE]).is_empty());
    }

    #[test]
    fn every_window_asset_is_listed_once_and_names_a_distinct_module() {
        let all = all_window_assets();
        let mut keys: Vec<&str> = all.iter().map(|a| a.key()).collect();
        let count = keys.len();
        keys.sort_unstable();
        keys.dedup();
        // specs of one PTX file share a key (entries are unioned by the loader); no key hides two different files
        assert!(keys.len() <= count);
        for key in &keys {
            let mut pins = all.iter().filter(|a| a.key() == *key).map(|a| (a.sha, a.ptx.len()));
            let first = pins.next().unwrap();
            assert!(pins.all(|p| p == first), "{key}: specs of one module disagree on the file");
        }
        assert!(UNBOUND_PRODUCERS.is_empty());
    }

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
}
