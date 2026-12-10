//! Construction and window recording of OriginalVerifier: opens the bank, records the window and commit graphs (fused
//! or per-layer commit), sets the PCIe mode and split, plus the CPU sink output accessor.

use super::{
    Context, Error, OriginalCapture, OriginalCapturePolicy, OriginalEventKind, OriginalNativeHeadGraphResources,
    OriginalStreamKind, OriginalVerifier, OriginalVerifyBank, OriginalVerifyCpuSink, OriginalVerifyGeometry,
    OriginalVerifyGraphResources, OriginalVerifyProfile, Result, combine, diag, window_plan,
};

/// `STRATA_COMMIT_SYNC`, read once (it sat on the per-round commit path).
pub(super) fn commit_sync_forced() -> bool {
    crate::settings::STRATA_COMMIT_SYNC.get()
}
impl OriginalVerifyCpuSink<'_, '_> {
    pub fn with_output<R>(&mut self, produce: impl FnOnce(&mut [f32]) -> Result<R>) -> Result<R> {
        let g = self.bank.geometry();
        let mut m = self.bank.physical.mapped[13].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        m.as_mut().ok_or(Error::ContextPoisoned)?.with_cpu_output(
            self.first * g.k * g.n * 4,
            self.rows * g.k * g.n,
            produce,
        )
    }
}
impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx, R> {
    pub fn new(context: &'ctx Context<'ctx>, geometry: OriginalVerifyGeometry) -> Result<Self> {
        let mut owner = Self::unopened();
        if let Err(primary) = owner.open(context, geometry) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    fn open(&mut self, context: &'ctx Context<'ctx>, geometry: OriginalVerifyGeometry) -> Result<()> {
        self.bank = Some(context.original_verify_bank(geometry)?);
        // #267 test hook, off unless set: withhold the last layer's flag in the N-th window (1-based).
        self.test_stall =
            crate::settings::var("STRATA_TEST_VERIFY_STALL")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
        self.registration =
            Some(diag::Registration::new(self.bank.as_ref().ok_or(Error::ContextPoisoned)?.host_words()?));
        self.copy = Some(context.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
        self.compute = Some(context.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
        self.event = Some(context.original_gpu_event(OriginalEventKind::Completion)?);
        Ok(())
    }
    pub(super) fn unopened() -> Self {
        Self {
            bank: None,
            compute: None,
            copy: None,
            window: std::array::from_fn(|_| None),
            commit: None,
            event: None,
            split: false,
            groups: [0; 8],
            commit_pending: false,
            window_ready: false,
            active: false,
            failed: false,
            windows: 0,
            commits: 0,
            resource_keys: None,
            completed_generation: None,
            completed_ids: [0; 8],
            registration: None,
            released: false,
            profile: OriginalVerifyProfile::default(),
            test_stall: 0,
        }
    }
    pub fn bank(&self) -> Result<&OriginalVerifyBank<'ctx>> {
        self.bank.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.bank.as_ref().map_or(0, OriginalVerifyBank::allocated_bytes)
    }
    pub(super) fn record_keys(&mut self, r: &R) -> Result<()> {
        r.verifier_journal().validate_bank(self.bank()?)?;
        r.verifier_qsa().validate_context(self.bank()?.physical.context)?;
        let keys = (r.verifier_journal().canonical_identity(), r.verifier_qsa().identity());
        if self.resource_keys.is_some_and(|old| old != keys) {
            return Err(Error::InvalidQwenShape);
        }
        self.resource_keys = Some(keys);
        Ok(())
    }
    /// `Verifier::set_pcie_mode` of the graphs about to be recorded (0 DMA, 2 copy kernel; 1, the mapped arena, is not
    /// ported): fixed by the first recorded window, so `publish_gpu_plan` stages the way every graph reads.
    pub(crate) fn set_pcie_mode(&mut self, mode: u8, roles: Option<Vec<[usize; 3]>>) -> Result<()> {
        if self.active || !matches!(mode, 0 | 2) || (mode == 2 && roles.is_none()) {
            return Err(Error::InvalidQwenShape);
        }
        let recorded = self.window.iter().any(Option::is_some) || self.commit.is_some();
        let bank = self.bank.as_mut().ok_or(Error::ContextPoisoned)?;
        if recorded && (bank.pcie_mode != mode || bank.pcie_roles != roles) {
            return Err(Error::InvalidQwenShape);
        }
        bank.pcie_mode = mode;
        bank.pcie_roles = roles;
        Ok(())
    }
    /// `WindowPolicy::resident_only` of the graphs about to be recorded: fixed by the first recorded window, like the
    /// PCIe mode, so the plan checks match what every graph reads.
    pub(crate) fn set_resident_only(&mut self, resident_only: bool) -> Result<()> {
        let recorded = self.window.iter().any(Option::is_some) || self.commit.is_some();
        let bank = self.bank.as_mut().ok_or(Error::ContextPoisoned)?;
        if self.active || (recorded && bank.resident_only != resident_only) {
            return Err(Error::InvalidQwenShape);
        }
        bank.resident_only = resident_only;
        Ok(())
    }
    pub fn set_split(&mut self, on: bool) -> Result<()> {
        if self.window.iter().any(Option::is_some) || self.active {
            return Err(Error::InvalidQwenShape);
        }
        self.split = on;
        Ok(())
    }
    pub fn record_window(
        &mut self,
        t: usize,
        resources: R,
        record: impl FnOnce(&mut OriginalCapture<'_, 'ctx>, &mut R, usize) -> Result<()>,
    ) -> Result<()> {
        self.check_window_request(t)?;
        self.record_keys(&resources)?;
        self.check_native_rows(&resources, t)?;
        let groups = window_plan::window_groups(t, self.split);
        let stream = self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
        let graph = stream.capture_owned(OriginalCapturePolicy::VerifierWindow, resources, |capture, r| {
            r.verifier_journal().capture_inputs(capture, t)?;
            record(capture, r, groups)
        })?;
        if crate::host_profile::enabled() {
            eprintln!("DBG graph window t={t} groups={groups} nodes={:?}", graph.nodes());
        }
        self.window[t - 1] = Some(graph);
        self.groups[t - 1] = groups;
        Ok(())
    }
    fn check_window_request(&self, t: usize) -> Result<()> {
        if self.failed
            || self.active
            || !(1..=self.bank()?.geometry().max_t).contains(&t)
            || self.window[t - 1].is_some()
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn check_native_rows(&self, resources: &R, t: usize) -> Result<()> {
        if resources.native_head_rows()?.rows() != t
            || resources.native_head_rows()?.completed_logits()?.len() != t * self.bank()?.geometry().vocabulary * 4
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub fn record_commit(
        &mut self,
        resources: R,
        mut record_extra: impl FnMut(&mut OriginalCapture<'_, 'ctx>, &mut R, usize) -> Result<()>,
    ) -> Result<()> {
        if self.failed || self.active || self.commit.is_some() {
            return Err(Error::InvalidQwenShape);
        }
        self.record_keys(&resources)?;
        let fused_commit = fused_commit_enabled(&resources)?;
        if fused_commit {
            resources.verifier_journal().load_draft_commit_asset()?;
        }
        self.capture_commit_graph(resources, fused_commit, &mut record_extra)?;
        if crate::host_profile::enabled() {
            eprintln!("DBG graph commit nodes={:?}", self.commit.as_ref().and_then(|g| g.nodes()));
        }
        Ok(())
    }
    fn capture_commit_graph(
        &mut self,
        resources: R,
        fused_commit: bool,
        record_extra: &mut impl FnMut(&mut OriginalCapture<'_, 'ctx>, &mut R, usize) -> Result<()>,
    ) -> Result<()> {
        let stream = self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
        self.commit = Some(stream.capture_owned(OriginalCapturePolicy::VerifierCommit, resources, |capture, r| {
            capture_commit_all(capture, r, fused_commit, &mut *record_extra)
        })?);
        Ok(())
    }
}

/// The model shape the sealed fused commit kernels (`draft_commit.ptx`, `draft_commit_qsa.ptx`) are compiled for.
fn fused_commit_shape(g: &OriginalVerifyGeometry) -> bool {
    let flash = leleka_model_profile::FLASH_NEXT.geometry.dims();
    g.layers == flash.layers && g.gdn_layers() == flash.gdn_layers() && g.value_heads == flash.value_heads
}

/// sm_120 only: the fused kernels have no sm_86 companion (ptx-sm86/MANIFEST.json), another card keeps the Original's
/// commit graph. Another model shape than the one they are compiled for keeps it too.
fn fused_commit_enabled<'ctx, R: OriginalVerifyGraphResources<'ctx>>(resources: &R) -> Result<bool> {
    Ok(crate::original_verify::draft::fused_commit()
        && fused_commit_shape(&resources.verifier_journal().geometry())
        && resources
            .verifier_journal()
            .window_device_attribute(crate::original_verify::gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?
            == 12)
}

/// The commit graph: begin, the GDN and QSA layers (fused or in the Original's order), then the PLE history commit.
fn capture_commit_all<'ctx, R: OriginalVerifyGraphResources<'ctx>>(
    capture: &mut OriginalCapture<'_, 'ctx>,
    r: &mut R,
    fused_commit: bool,
    record_extra: &mut impl FnMut(&mut OriginalCapture<'_, 'ctx>, &mut R, usize) -> Result<()>,
) -> Result<()> {
    r.verifier_journal().capture_commit_begin(capture)?;
    if fused_commit {
        capture_fused_layers(capture, r, record_extra)?;
    } else {
        capture_plain_layers(capture, r, record_extra)?;
    }
    if r.verifier_journal().ple.is_some() {
        r.verifier_journal().capture_ple_commit(capture)?;
    }
    Ok(())
}

/// draft-round: the layers are independent; one launch per kind (GDN, QSA) instead of 182 nodes. A QSA with retained
/// angle tables keeps its per-layer commit.
fn capture_fused_layers<'ctx, R: OriginalVerifyGraphResources<'ctx>>(
    capture: &mut OriginalCapture<'_, 'ctx>,
    r: &mut R,
    record_extra: &mut impl FnMut(&mut OriginalCapture<'_, 'ctx>, &mut R, usize) -> Result<()>,
) -> Result<()> {
    r.verifier_journal().capture_commit_gdn_fused(capture)?;
    let qsa_layers = r.verifier_journal().geometry().qsa_layers();
    if r.verifier_qsa().capture_commit_fused(r.verifier_journal(), capture)? {
        for layer in (0..qsa_layers).map(window_plan::qsa_layer) {
            record_extra(capture, r, layer)?;
        }
        return Ok(());
    }
    let (mut qi, layers) = (0, r.verifier_journal().geometry().layers);
    for layer in 0..layers {
        if window_plan::is_qsa_layer(layer) {
            r.verifier_qsa().capture_commit_layer(r.verifier_journal(), capture, qi)?;
            record_extra(capture, r, layer)?;
            qi += 1
        }
    }
    Ok(())
}

fn capture_plain_layers<'ctx, R: OriginalVerifyGraphResources<'ctx>>(
    capture: &mut OriginalCapture<'_, 'ctx>,
    r: &mut R,
    record_extra: &mut impl FnMut(&mut OriginalCapture<'_, 'ctx>, &mut R, usize) -> Result<()>,
) -> Result<()> {
    let (mut gi, mut qi, layers) = (0, 0, r.verifier_journal().geometry().layers);
    for layer in 0..layers {
        if window_plan::is_qsa_layer(layer) {
            r.verifier_qsa().capture_commit_layer(r.verifier_journal(), capture, qi)?;
            record_extra(capture, r, layer)?;
            qi += 1
        } else {
            r.verifier_journal().capture_commit_layer(capture, gi)?;
            gi += 1
        }
    }
    Ok(())
}
