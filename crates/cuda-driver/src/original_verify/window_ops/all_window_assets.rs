//! Resources of a recorded verify window: the list of every sealed kernel asset, the expert layout, and the window
//! resource bundle that attaches projections, GR, QSA and MoE bindings, loads assets before capture and serves weights.

use super::{
    AssetSpec, Context, Error, GdnProjectionAddrs, GrConfig, HcHalf, MoeLayerAddrs, OriginalGraphResources,
    OriginalNativeEmbedRows, OriginalNativeHeadGraphResources, OriginalVerifyExpertFormats, OriginalVerifyExpertLayout,
    OriginalVerifyGdnJournal, OriginalVerifyGrBinding, OriginalVerifyGraphResources, OriginalVerifyMoeBinding,
    OriginalVerifyProjBinding, OriginalVerifyQsaBinding, OriginalVerifyQsaKvBinding, OriginalVerifyResources,
    OriginalVerifyWindowResources, Planner, QsaLayerAddrs, QsaProjectionAddrs, QsaRope, Result, WINDOW_LAYERS,
    WindowPolicy, WindowWeights, chain, down, gr, hits_combine, moe, proj, qsa, resources, sm120, wait_rows,
};

/// Every kernel asset a window can launch from (all families), regardless of what is attached.
pub(in super::super) fn all_window_assets() -> Vec<&'static AssetSpec> {
    let mut all = Vec::new();
    all.extend(proj::mmvq_assets());
    for family in [
        gr::assets(),
        qsa::assets(),
        qsa::cluster_assets(&qsa::OriginalVerifyQsaPolicy {
            cluster_topk: true,
            ..qsa::OriginalVerifyQsaPolicy::mode17()
        }),
        moe::assets(),
    ] {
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
/// (`crates/cuda-driver/seal-plans/cuda-seal-plan-additions-window.json`).
pub fn unsealed_window_assets() -> Vec<&'static str> {
    unsealed_keys(all_window_assets())
}

/// The distinct module keys, in order, of the specs that are not sealed.
pub(super) fn unsealed_keys(specs: impl IntoIterator<Item = &'static AssetSpec>) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for spec in specs {
        if spec.sealed().is_err() && !out.contains(&spec.key()) {
            out.push(spec.key());
        }
    }
    out
}
impl OriginalVerifyExpertLayout {
    pub fn new(blob_bytes: impl Into<Vec<usize>>, max_blob: usize) -> Result<Self> {
        let blob_bytes = blob_bytes.into();
        let counted = (1..=WINDOW_LAYERS).contains(&blob_bytes.len());
        if !counted || blob_bytes.iter().any(|&b| b == 0 || b % 16 != 0 || b > max_blob) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { blob_bytes, role_bytes: None })
    }
    /// The per-layer gate/up/down span lengths of the port's three-span source: each a whole number of 16-byte
    /// words, together exactly the layer's blob (the staging slot the PCIe copy fills).
    pub fn with_role_bytes(mut self, role_bytes: impl Into<Vec<[usize; 3]>>) -> Result<Self> {
        let role_bytes = role_bytes.into();
        if role_bytes.len() != self.blob_bytes.len() {
            return Err(Error::InvalidQwenShape);
        }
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
            .ok_or(Error::InvalidDriverValue(
                "Original verifier producer unbound: pcie_stage: expert span sizes not attached",
            ))?
            .get(layer)
            .copied()
            .ok_or(Error::InvalidQwenShape)
    }
}
impl<'ctx> OriginalVerifyWindowResources<'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        base: OriginalVerifyResources<'ctx>,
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
    pub fn with_projections(mut self, proj: OriginalVerifyProjBinding<'ctx>) -> Result<Self> {
        let context = self.base.journal.context();
        let geometry = self.base.journal.geometry();
        proj.admit_all(context, &geometry)?;
        self.proj = Some(proj);
        Ok(self)
    }
    /// Attach the hyper-connection weights (`hc_read`, `final_write`, `head`, and `ple_layer1` with PLE).
    /// The PLE binding must match the journal: present exactly when the window carries a PLE history, and
    /// the SAME history buffer the journal snapshots.
    pub fn with_gr(mut self, gr: OriginalVerifyGrBinding<'ctx>) -> Result<Self> {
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
    pub fn with_qsa(mut self, qsa: OriginalVerifyQsaBinding<'ctx>) -> Result<Self> {
        qsa.validate_context(self.base.journal.context())?;
        let geometry = self.base.journal.geometry();
        if self.base.qsa.layers() != geometry.qsa_layers() {
            return Err(Error::InvalidQwenShape);
        }
        for q in 0..geometry.qsa_layers() {
            OriginalVerifyQsaKvBinding::from_journal(&self.base.qsa, q)?.validate(&geometry)?;
        }
        self.qsa = Some(qsa);
        Ok(self)
    }
    /// Attach the router / shared-expert weights and the routed experts' formats. The formats' blob sizes must
    /// equal the expert layout this graph stages PCIe blobs with.
    pub fn with_moe(mut self, moe: OriginalVerifyMoeBinding<'ctx>) -> Result<Self> {
        moe.validate_context(self.base.journal.context())?;
        for layer in 0..self.base.journal.geometry().layers {
            if moe.formats().blob_bytes(layer)? != self.experts.blob_bytes(layer)? {
                return Err(Error::InvalidQwenShape);
            }
        }
        self.moe = Some(moe);
        Ok(self)
    }
    /// Every sealed asset the attached producers may launch from. Loaded once, BEFORE capture
    /// (module loading is not capturable); a missing/unsealed asset fails closed by name.
    pub(super) fn required_assets(&self, policy: &WindowPolicy) -> Vec<&'static AssetSpec> {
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
            assets.extend(qsa::fused_prelude::assets(policy.qsa.fused_prelude));
        }
        if let Some(binding) = &self.moe {
            assets.extend(moe::assets());
            assets.extend(moe::trellis_assets(binding.formats()));
            if policy.gu_swiglu {
                assets.push(&sm120::GU_SWIGLU);
            }
        }
        assets.extend(wait_rows::assets(policy.ffn)); // D3 WAIT_M_ROWS (sm120_wait_copy_rows.ptx)
        assets.extend(chain::assets());
        // D1 DOWN_SUB16: a requested switch whose asset is unsealed refuses the recording
        assets.extend(down::assets(policy.ffn.down_sub16));
        assets.extend(hits_combine::assets(policy.ffn)); // D2 HITS_IN_COMBINE
        assets
    }
    /// Pre-capture work: load the sealed modules, read the card's fused-GR decisions, raise the dynamic
    /// shared-memory limits Original raises once. Any failure leaves the window unrecorded.
    pub(super) fn prepare(&mut self, policy: &WindowPolicy) -> Result<()> {
        let cfg = GrConfig::query(&self.base.journal, policy.gr_variant, policy.native_mmvf)?;
        // claude/u5a-gr-down-fused: LELEKA_SM120_GR_DOWN_FUSED, decided before the assets are loaded
        let cfg = cfg.with_fused_down(gr::fused_down::resolve(&self.base.journal, &cfg)?);
        // claude/tail-fusion: LELEKA_SM120_HEAD_CHAIN_BATCH, decided before the assets are loaded
        let cfg = cfg.with_head_chain_batch(gr::head_chain::resolve(&self.base.journal, &cfg)?);
        let mut assets = self.required_assets(policy);
        assets.extend(gr::fused_down::assets(cfg.down_fused));
        assets.extend(gr::head_chain::assets(cfg.head_chain_batch));
        self.base.journal.ensure_window_assets(&assets)?;
        let mut attributes = Vec::new();
        if self.gr.is_some() {
            attributes.extend(gr::shared_attributes(&cfg));
            attributes.extend(gr::fused_down::shared_attributes(&cfg));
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
impl WindowWeights for OriginalVerifyWindowResources<'_> {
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
        QsaRope::from_rope(self.base.qsa.rope())
    }
    fn moe(&self, layer: usize) -> Result<MoeLayerAddrs> {
        self.moe.as_ref().ok_or(unattached!("router", "router / shared-expert weights"))?.addrs(layer)
    }
    fn expert_formats(&self) -> Result<&OriginalVerifyExpertFormats> {
        Ok(self.moe.as_ref().ok_or(unattached!("expert_groups", "routed expert formats"))?.formats())
    }
}
impl resources::Sealed for OriginalVerifyWindowResources<'_> {}
impl OriginalGraphResources for OriginalVerifyWindowResources<'_> {
    fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        self.base.validate_context(context)?;
        self.embed.validate_context(context)
    }
}
impl<'ctx> OriginalVerifyGraphResources<'ctx> for OriginalVerifyWindowResources<'ctx> {
    fn verifier_qsa(&self) -> &crate::OriginalVerifyQsaJournal<'ctx> {
        self.base.verifier_qsa()
    }
    fn verifier_journal(&self) -> &OriginalVerifyGdnJournal<'ctx> {
        self.base.verifier_journal()
    }
}
impl<'ctx> OriginalNativeHeadGraphResources<'ctx> for OriginalVerifyWindowResources<'ctx> {
    fn native_head_rows(&self) -> Result<&crate::OriginalNativeHeadRows<'ctx>> {
        self.base.native_head_rows()
    }
    fn native_head_rows_mut(&mut self) -> Result<&mut crate::OriginalNativeHeadRows<'ctx>> {
        self.base.native_head_rows_mut()
    }
}
