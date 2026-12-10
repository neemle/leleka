//! Producers of one prompt layer on the device: the full GDN layer (state in, compute, state out) and the resident
//! QSA layer (setup, projections, indexer, attention, seal), plus the layer lap timing of the command profile.
//! End state enters the journal only from the completed whole-layer producer.

use super::{
    Context, DenseWeightCache, Error, GrRole, InputReady, LayerId, ModelBinding, OriginalDeviceBlock,
    OriginalDeviceGrRead, OriginalDeviceNormedResidual, OriginalPromptDevice, OriginalPromptTxn,
    PromptDeviceNormedRows, PromptDeviceRead, PromptWeights, QwenStepTxn, Result, TokenLayer, micro_driver_error,
    run_transfer,
};

use super::super::super::gdn::chunk_device::{ChunkEdge, GdnChunkDevice};
use super::super::super::gdn::{GdnPrior, PromptLayer, PromptProgram, PromptSource};
use super::super::super::qsa_index::prompt_device::resident_device::{
    ResidentCompleteDevices, ResidentPrepareDevices, ResidentQsaCompleted, ResidentQsaLayer, ResidentQsaOwners,
    ResidentQsaPrior, ResidentQsaSelection, ResidentSealOwners,
};
use super::super::super::session::chunk::{GdnChunkRow, GdnChunkSeal, GdnChunkStart};
use std::cell::RefMut;

/// Host timing laps of one prompt layer producer (`command_profile`): recorded only when that is enabled.
pub(super) struct Lap {
    timed: bool,
    mark: std::time::Instant,
    tag: &'static str,
}
impl Lap {
    pub(super) fn new(tag: &'static str) -> Self {
        Self { timed: leleka_cuda_driver::command_profile::enabled(), mark: std::time::Instant::now(), tag }
    }
    /// A lap that never records.
    pub(super) fn off() -> Self {
        Self { timed: false, mark: std::time::Instant::now(), tag: "" }
    }
    pub(super) fn at(&mut self, index: usize, label: &'static str) {
        if self.timed {
            leleka_cuda_driver::command_profile::record(self.tag, index, label, self.mark.elapsed());
            self.mark = std::time::Instant::now();
        }
    }
}

/// One prompt GDN layer between its state-in and its state-out: the prior, the chunk start and the device owner.
pub(super) struct GdnLayer<'ctx> {
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    prior: GdnPrior,
    start: GdnChunkStart,
    owner: GdnChunkDevice<'ctx>,
}
impl<'ctx> GdnLayer<'ctx> {
    pub(super) fn enter(
        weights: PromptWeights<'_, 'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        site: PromptLayerSite<'ctx>,
        lap: &mut Lap,
    ) -> Result<(Self, Vec<GdnChunkRow>)> {
        let PromptWeights { binding, dense } = weights;
        let PromptLayerSite { layer, context } = site;
        let prior = txn.gdn_prior(layer)?;
        lap.at(1, "in: gdn_prior");
        let (start, rows) = GdnChunkStart::from_original_prompt(txn, layer, &prior)?;
        lap.at(2, "in: chunk start + row keys");
        let owner = GdnChunkDevice::new(binding, context, dense, start.clone())?;
        lap.at(3, "in: chunk device (state upload, alloc)");
        Ok((Self { context, layer, prior, start, owner }, rows))
    }
    pub(super) fn compute<'arena, 'loan>(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        source: PromptSource<'arena, 'loan, 'ctx>,
        gdn: &mut leleka_cuda_driver::OriginalGdnPromptDevice<'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, Vec<ChunkEdge>)> {
        let context = self.context;
        let mut workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let prompt = PromptLayer { binding, layer: self.layer, cache: dense, current: context };
        let program = PromptProgram { producer: gdn, workspace: &mut workspace };
        super::super::super::gdn::GdnStage::produce_prompt_device(prompt, &mut self.owner, source, program)
    }
    pub(super) fn leave(
        self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &OriginalPromptTxn<'_, '_>,
        edges: Vec<ChunkEdge>,
        lap: &mut Lap,
    ) -> Result<()> {
        let PromptWeights { binding, dense } = weights;
        let seal = GdnChunkSeal::from_original_prompt(txn, &self.start, edges)?;
        lap.at(5, "out: seal (row edges)");
        let next = self.owner.finish(seal, binding, dense)?;
        lap.at(6, "out: owner.finish (download, mirror)");
        txn.stage_gdn(&self.prior, next)?;
        lap.at(7, "out: stage_gdn");
        Ok(())
    }
}

/// Which layer of the prompt a GDN producer runs and the device context it runs on.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptLayerSite<'ctx> {
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
}

/// End-state is staged only from the same completed whole-layer producer.
pub(in super::super) fn produce_original_gdn<'arena, 'loan, 'ctx>(
    weights: PromptWeights<'_, 'ctx>,
    txn: &OriginalPromptTxn<'_, '_>,
    site: PromptLayerSite<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    gdn: &mut leleka_cuda_driver::OriginalGdnPromptDevice<'ctx>,
) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
    use super::super::super::prefill_profile::{Stage as P, span};
    let PromptWeights { binding, dense } = weights;
    let context = site.context;
    let drain = Some(context);
    let mut lap = Lap::new("gdn-host");
    let state_in = span(P::GdnStateIn, drain);
    let (mut state, rows) = GdnLayer::enter(weights, txn, site, &mut lap)?;
    drop(state_in);
    let compute = span(P::GdnCompute, drain);
    let (block, edges) = state.compute(binding, dense, PromptSource { rows, read }, gdn)?;
    drop(compute);
    lap.at(4, "compute: produce_prompt_device");
    let _state_out = span(P::GdnStateOut, drain);
    state.leave(weights, txn, edges, &mut lap)?;
    Ok(block)
}

/// The devices of one resident QSA layer: its index/KV owner, the prompt producer, the transport and the attention.
pub(in crate::qwen_forward) struct QsaLayerDevices<'a, 'ctx> {
    pub(in crate::qwen_forward) layer_owner: &'a mut ResidentQsaLayer<'ctx>,
    pub(in crate::qwen_forward) qsa: &'a mut leleka_cuda_driver::OriginalQsaResidentPromptDevice<'ctx>,
    pub(in crate::qwen_forward) transport: &'a mut leleka_cuda_driver::OriginalQsaResidentTransport<'ctx>,
    pub(in crate::qwen_forward) attention: &'a mut leleka_cuda_driver::OriginalQsaResidentAttention<'ctx>,
}

/// One prompt QSA layer between its host setup and its stage: inputs, prior and the batch workspace.
struct QsaLayerRun<'a, 's, 'ctx> {
    binding: &'a ModelBinding,
    dense: &'a DenseWeightCache<'ctx>,
    txn: &'a OriginalPromptTxn<'s, 'ctx>,
    inputs: Vec<&'a InputReady>,
    prior: ResidentQsaPrior<'ctx>,
    workspace: RefMut<'a, leleka_cuda_driver::NativeBatchWorkspace<'ctx>>,
    lap: Lap,
}
impl<'a, 's, 'ctx> QsaLayerRun<'a, 's, 'ctx> {
    fn new(
        binding: &'a ModelBinding,
        dense: &'a DenseWeightCache<'ctx>,
        txn: &'a OriginalPromptTxn<'s, 'ctx>,
        context: &'ctx Context<'ctx>,
        layer: LayerId,
    ) -> Result<Self> {
        let mut lap = Lap::new("qsa-host");
        txn.validate_phase(GrRole::Attention(layer.get()), true)?;
        let inputs = txn.input_references()?;
        let prior = txn.qsa_prior(binding, layer)?;
        let workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        lap.at(1, "host setup");
        Ok(Self { binding, dense, txn, inputs, prior, workspace, lap })
    }
    /// The layer's prior-KV prefix copy starts on a side stream now and overlaps the projections and the indexer
    /// (a no-op unless LELEKA_PREFILL_QSA_PREFETCH).
    fn prepare<'lease, 'index, 'arena, 'loan>(
        &mut self,
        layer_owner: &'index mut ResidentQsaLayer<'ctx>,
        qsa: &'lease mut leleka_cuda_driver::OriginalQsaResidentPromptDevice<'ctx>,
        transport: &mut leleka_cuda_driver::OriginalQsaResidentTransport<'ctx>,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    ) -> Result<ResidentQsaSelection<'lease, 'index, 'a, 'arena, 'loan, 'ctx>> {
        layer_owner.begin_prefix(&mut self.workspace, transport, &self.prior, &read)?;
        let session = self.txn.original_session();
        let owners = ResidentQsaOwners { binding: self.binding, cache: self.dense, session };
        let devices = ResidentPrepareDevices { producer: qsa, read, workspace: &mut self.workspace };
        let prepared = layer_owner.prepare(owners, &self.inputs, &self.prior, devices);
        let selected = match prepared {
            Ok(selected) => selected,
            Err(error) => {
                let _ = transport.cancel_prefix();
                return Err(error);
            }
        };
        self.lap.at(2, "prepare (index, projections)");
        Ok(selected)
    }
    fn complete<'lease, 'index, 'arena, 'loan>(
        &mut self,
        selected: ResidentQsaSelection<'lease, 'index, 'a, 'arena, 'loan, 'ctx>,
        transport: &mut leleka_cuda_driver::OriginalQsaResidentTransport<'ctx>,
        attention: &mut leleka_cuda_driver::OriginalQsaResidentAttention<'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, ResidentQsaCompleted<'index, 'a, 'ctx>)> {
        let session = self.txn.original_session();
        let owners = ResidentQsaOwners { binding: self.binding, cache: self.dense, session };
        let devices = ResidentCompleteDevices { workspace: &mut self.workspace, stage: transport, attention };
        let done = selected.complete(owners, devices)?;
        self.lap.at(3, "complete (kv, attention, out)");
        Ok(done)
    }
    fn seal(
        mut self,
        completed: ResidentQsaCompleted<'_, '_, 'ctx>,
        qsa: &mut leleka_cuda_driver::OriginalQsaResidentPromptDevice<'ctx>,
    ) -> Result<()> {
        let session = self.txn.original_session();
        completed.validate_rows(self.binding, self.dense, session, &self.inputs)?;
        self.lap.at(4, "validate_rows");
        let accepted = self.txn.len();
        let (binding, cache, workspace) = (self.binding, self.dense, &mut self.workspace);
        let owners = ResidentSealOwners { binding, cache, session, producer: qsa, workspace };
        let seal = completed.seal_prefix(owners, &self.inputs, accepted)?;
        self.lap.at(5, "seal_prefix");
        drop(self.workspace);
        self.txn.stage_qsa(self.binding, self.dense, seal)?;
        self.lap.at(6, "stage_qsa");
        Ok(())
    }
}
pub(in super::super) fn produce_original_qsa<'arena, 'loan, 'ctx>(
    weights: PromptWeights<'_, 'ctx>,
    txn: &OriginalPromptTxn<'_, 'ctx>,
    site: PromptLayerSite<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    devices: QsaLayerDevices<'_, 'ctx>,
) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
    let PromptWeights { binding, dense } = weights;
    let PromptLayerSite { layer, context } = site;
    let QsaLayerDevices { layer_owner, qsa, transport, attention } = devices;
    let mut run = QsaLayerRun::new(binding, dense, txn, context, layer)?;
    let selected = run.prepare(layer_owner, qsa, transport, read)?;
    let (block, completed) = run.complete(selected, transport, attention)?;
    run.seal(completed, qsa)?;
    Ok(block)
}
impl<'weight, 'source, 'arena, 'loan, 'ctx> PromptDeviceNormedRows<'weight, 'source, 'arena, 'loan, 'ctx> {
    /// Diagnostic (`LELEKA_Q4_PREFILL_TAP`): row `index` of the residual R as it stands now, one `hc * n` host row.
    pub(in crate::qwen_forward) fn tap_row(&mut self, index: usize) -> Result<Box<[f32]>> {
        self.device.read_prompt_row(index).map_err(micro_driver_error)
    }
    pub(in crate::qwen_forward) fn validate_original_rows(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
    ) -> Result<()> {
        self.sources.original_all(binding, cache, false)
    }
    pub(in crate::qwen_forward) fn validate_row(
        &mut self,
        weights: PromptWeights<'_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        index: usize,
        role: GrRole,
    ) -> Result<TokenLayer> {
        if index != self.sources.validated {
            return Err(Error::IdentityMismatch);
        }
        let id = self.sources.current(weights, txn, index, role)?;
        self.sources.validated += 1;
        Ok(id)
    }
    pub(in crate::qwen_forward) fn read(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        producer: &mut OriginalPromptDevice<'ctx>,
    ) -> Result<PromptDeviceRead<'source, 'arena, 'loan, 'ctx>> {
        self.sources.begin_read(binding, cache, self.sources.role)?;
        let context = self.sources.context;
        let weights = PromptWeights::new(binding, cache);
        let device = Self::read_device(self.device, weights, context, producer, self.sources.role)?;
        self.sources.validate(binding, cache)?;
        if let Some(phase) = self.sources.original_phase()? {
            phase.read(self.sources.role)?;
        }
        let mut sources = self.sources;
        sources.validated = 0;
        Ok(PromptDeviceRead { sources, device })
    }
    fn read_device(
        device: OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>,
        weights: PromptWeights<'_, 'ctx>,
        context: &Context<'_>,
        producer: &mut OriginalPromptDevice<'ctx>,
        role: GrRole,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        let PromptWeights { binding, dense: cache } = weights;
        let resident = cache.gr(binding, role)?;
        if !resident.weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let [gamma, down, up, inject] = cache.gr_buffers(resident)?.map(|w| w.ok_or(Error::IdentityMismatch));
        run_transfer(weights, context, producer, (), |producer, workspace| {
            producer
                .read_gr_normed(device, workspace, [gamma?, down?, up?, inject?], resident.weights.epsilon())
                .map_err(micro_driver_error)
        })
    }
}
impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRead<'source, 'arena, 'loan, 'ctx> {
    /// Original caller eligibility additionally excludes cvec/unfused modes.
    /// This selected native path cannot carry a norm across the actual PLE
    /// boundary or final layer. Those use complete_with and plain next read.
    pub(in crate::qwen_forward) fn complete_with_normed<'weight>(
        self,
        weights: PromptWeights<'weight, 'ctx>,
        producer: &mut OriginalPromptDevice<'ctx>,
        next_role: GrRole,
        produce: impl FnOnce(OriginalDeviceGrRead<'arena, 'loan, 'ctx>) -> DeviceBlockResult<'arena, 'loan, 'ctx>,
    ) -> Result<PromptDeviceNormedRows<'weight, 'source, 'arena, 'loan, 'ctx>> {
        let PromptWeights { binding, dense: cache } = weights;
        self.check_normed_step(binding, cache, next_role)?;
        let (gamma, epsilon) = normed_gamma(binding, cache, next_role)?;
        let block = produce_block(self.device, produce)?;
        self.sources.validate(binding, cache)?;
        let context = self.sources.context;
        let span = inject_span(context);
        let device = run_transfer(weights, context, producer, span, |producer, workspace| {
            producer.inject_gr_fused(block, workspace, gamma, epsilon).map_err(micro_driver_error)
        })?;
        self.sources.validate(binding, cache)?;
        if let Some(phase) = self.sources.original_phase()? {
            phase.inject(self.sources.role, next_role)?;
        }
        let mut sources = self.sources;
        sources.role = next_role;
        sources.validated = 0;
        Ok(PromptDeviceNormedRows { sources, device })
    }
    fn check_normed_step(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        next_role: GrRole,
    ) -> Result<()> {
        self.sources.validate(binding, cache)?;
        if self.sources.validated != self.sources.rows.len() {
            return Err(Error::IdentityMismatch);
        }
        let expected = match self.sources.role {
            GrRole::Attention(l) => GrRole::Ffn(l),
            GrRole::Ffn(l) => GrRole::Attention(l.checked_add(1).ok_or(Error::Overflow)?),
            GrRole::Final => return Err(Error::IdentityMismatch),
        };
        let layer = match next_role {
            GrRole::Attention(l) | GrRole::Ffn(l) => l,
            GrRole::Final => return Err(Error::IdentityMismatch),
        };
        if next_role != expected || next_role == GrRole::Attention(1) || layer >= binding.layer_count() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

/// The next layer's gamma (the norm the fused injection carries) and its epsilon.
fn normed_gamma<'w, 'ctx>(
    binding: &ModelBinding,
    cache: &'w DenseWeightCache<'ctx>,
    role: GrRole,
) -> Result<(&'w leleka_cuda_driver::DeviceBuffer<'ctx>, f32)> {
    let resident = cache.gr(binding, role)?;
    if !resident.weights.matches(&binding.identity(), role) {
        return Err(Error::IdentityMismatch);
    }
    let gamma = cache.gr_buffers(resident)?[0].ok_or(Error::IdentityMismatch)?;
    Ok((gamma, resident.weights.epsilon()))
}

/// What a block producer returns: the block of the device read's lease.
pub(super) type DeviceBlockResult<'arena, 'loan, 'ctx> = Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>>;

/// The producer consumes the device read and must return a block of the very same lease.
pub(super) fn produce_block<'arena, 'loan, 'ctx>(
    device: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    produce: impl FnOnce(OriginalDeviceGrRead<'arena, 'loan, 'ctx>) -> DeviceBlockResult<'arena, 'loan, 'ctx>,
) -> DeviceBlockResult<'arena, 'loan, 'ctx> {
    let identity = device.lease_identity();
    let block = produce(device)?;
    if !identity.same_lease(&block.lease_identity()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(block)
}

/// The profiling span of the GR injection, synchronized with the context when `LELEKA_PREFILL_PROFILE_SYNC` is set.
pub(super) fn inject_span<'a>(context: &'a Context<'_>) -> super::super::super::prefill_profile::Span<'a> {
    use super::super::super::prefill_profile::{Stage, span};
    span(Stage::Inject, Some(context))
}
