//! Builds an `OriginalPromptExecutor`: the prompt, GDN, QSA and MTP device owners and the twelve resident QSA layers.
//! Also the drafter hooks the serve host calls on it (RT bank selection, prompt length, draft limit, idle, KV
//! restore).

use super::{
    BoundLayerKind, Context, DenseWeightCache, DraftAttachmentTables, DraftAttachmentTarget, Error,
    ExecutorSizing, ExecutorTarget, GrNativeProfile, LayerId, ModelBinding, MoeWeightCache, OriginalDraftSession,
    OriginalMtpFullAssembly, OriginalMtpFullOwner, OriginalMtpLoadError, OriginalPromptEmbedding,
    OriginalPromptExecutor, PleBf16Mode, PromptWeights, QsaNativePacking, QwenSession, ResidentQsaLayer,
    ResidentQsaOwners, Result, RetainedOriginalMtpWeights, RtMtpLoad, driver_error,
};
use leleka_cuda_driver::{GdnPromptOptions, NativeBatchWorkspace};

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// Eager model/session owners precede expert prefix planning. The twelve
    /// resident checkpoints are installed together only after all producers exist.
    pub(in crate::qwen_forward) fn new(
        target: ExecutorTarget<'_, 'ctx>,
        moe: &MoeWeightCache<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        sizing: ExecutorSizing,
    ) -> Result<Self> {
        // Pinned-pack source: the MoE cache already holds and charged the roles.
        let retained = moe.retain_original_mtp_weights(target.weights.binding, target.context)?;
        Self::new_with_mtp_weights(target, retained, embedding, sizing)
    }
    /// Same construction over any retained MTP role bank (the pinned pack, or
    /// the Original-literal RT directory bank of `select_rt_mtp`).
    pub(in crate::qwen_forward) fn new_with_mtp_weights(
        target: ExecutorTarget<'_, 'ctx>,
        retained: RetainedOriginalMtpWeights<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        sizing: ExecutorSizing,
    ) -> Result<Self> {
        let ExecutorTarget { weights: PromptWeights { binding, dense }, session, context } = target;
        let ExecutorSizing { capacity, max_t, fused } = sizing;
        Self::check_construction(binding, dense, session, context, (capacity, max_t))?;
        let mut owner = Self::empty(binding, context, (capacity, max_t, fused));
        let result = owner.build_owners(binding, (dense, session), retained, embedding);
        if let Err(primary) = result {
            let _ = owner.close_inner();
            return Err(primary);
        }
        Ok(owner)
    }

    fn check_construction(
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        (capacity, max_t): (usize, usize),
    ) -> Result<()> {
        if binding.layer_count() as usize != binding.dims().layers
            || !(1..=8192).contains(&capacity)
            || !(1..=8).contains(&max_t)
            || dense.native_prompt_capacity(binding, context)? != capacity
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// An executor that owns nothing yet; `build_owners` fills it in.
    fn empty(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        (capacity, max_t, fused): (usize, usize, bool),
    ) -> Self {
        Self {
            context,
            binding: binding.identity(),
            capacity,
            fused,
            park_fast: binding.settings().serve.prefix_park_fast,
            prompt: None,
            gdn: None,
            qsa: None,
            transport: None,
            attention: None,
            mtp_prefill: None,
            mtp_scalar: None,
            mtp_scalar_weights: None,
            mtp_weights: None,
            mtp_full: None,
            max_t,
            layers: std::array::from_fn(|_| None),
            failed: false,
        }
    }

    /// Every device owner of the executor, then the twelve resident QSA layers and their seed set.
    fn build_owners(
        &mut self,
        binding: &ModelBinding,
        (dense, session): (&DenseWeightCache<'ctx>, &mut QwenSession<'ctx>),
        retained: RetainedOriginalMtpWeights<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
    ) -> Result<()> {
        self.build_prompt_devices(binding.settings().serve.prefill_gdn_tc)?;
        self.retain_mtp(binding, retained, embedding)?;
        self.build_qsa_layers(binding, dense, session)
    }

    fn build_prompt_devices(&mut self, tensor_core_scan: bool) -> Result<()> {
        let (context, capacity) = (self.context, self.capacity);
        let prompt = context.original_prompt_device(capacity, PleBf16Mode::HighOnly, GrNativeProfile::HighOnly);
        self.prompt = Some(prompt.map_err(driver_error)?);
        // LELEKA_PREFILL_GDN_TC (EXPERIMENTAL, LOSSY, off by default): the tensor-core scan of the prompt recurrence
        let options = GdnPromptOptions { tensor_core_scan };
        let gdn = context.original_gdn_prompt_device_with(capacity, GrNativeProfile::HighOnly, options);
        self.gdn = Some(gdn.map_err(driver_error)?);
        let qsa = context.original_qsa_resident_prompt_device(capacity, QsaNativePacking::HighOnly);
        self.qsa = Some(qsa.map_err(driver_error)?);
        self.transport = Some(context.original_qsa_resident_transport().map_err(driver_error)?);
        self.attention = Some(context.original_qsa_resident_attention(capacity).map_err(driver_error)?);
        self.mtp_prefill = Some(context.original_mtp_prefill().map_err(driver_error)?);
        Ok(())
    }

    fn retain_mtp(
        &mut self,
        binding: &ModelBinding,
        retained: RetainedOriginalMtpWeights<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
    ) -> Result<()> {
        let (context, capacity, max_t) = (self.context, self.capacity, self.max_t);
        self.mtp_scalar_weights = Some(retained.scalar_prefill_weights(binding, context, embedding)?);
        self.mtp_weights = Some(retained);
        self.mtp_scalar = Some(context.original_mtp_scalar_prefill(max_t, capacity).map_err(driver_error)?);
        Ok(())
    }

    fn build_qsa_layers(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &mut QwenSession<'ctx>,
    ) -> Result<()> {
        let context = self.context;
        let mut workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        for layer in binding.ordered_layers() {
            if layer.kind() == BoundLayerKind::Qsa {
                let resident =
                    Self::resident_layer(binding, (dense, session), (layer.index(), context), &mut workspace);
                self.layers[layer.index() as usize] = Some(resident?);
            }
        }
        drop(workspace);
        let priors = std::array::from_fn(|slot| self.layers[slot].as_ref().map(ResidentQsaLayer::current));
        session.install_original_qsa_seed_set(binding, priors)?;
        Ok(())
    }

    /// One resident QSA layer: the seed of the session, a fresh index and an original mapped K/V journal.
    fn resident_layer(
        binding: &ModelBinding,
        (dense, session): (&DenseWeightCache<'ctx>, &mut QwenSession<'ctx>),
        (index, context): (u32, &'ctx Context<'ctx>),
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaLayer<'ctx>> {
        let id = LayerId::new(index as u64, binding.identity().layer_dimension())?;
        let empty = session.original_qsa_seed(binding, id)?;
        let resident_index = context.original_qsa_resident_index().map_err(driver_error)?;
        let kv = context.qsa_prompt_kv().map_err(driver_error)?.into_original_mapped_journal();
        let kv = kv.map_err(driver_error)?;
        let owners = ResidentQsaOwners { binding, cache: dense, session };
        ResidentQsaLayer::new(owners, &empty, resident_index, kv, workspace)
    }
    /// The immutable MTP roles this executor retains (the RT bank's on the product path).
    pub(in crate::qwen_forward) fn retained_mtp_weights(&self) -> Option<&RetainedOriginalMtpWeights<'ctx>> {
        self.mtp_weights.as_ref()
    }
    /// Joins the source-created full MTP graph owner to this exact prompt
    /// executor.  The draft session is validated against the same target
    /// session before it leaves the assembly, so callers cannot pair a full
    /// graph with a separately allocated MTP ring.
    pub(in crate::qwen_forward) fn install_full_mtp(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        assembly: OriginalMtpFullAssembly<'ctx>,
    ) -> Result<OriginalDraftSession<'ctx>> {
        if self.failed
            || self.context.is_poisoned()
            || !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, session.mtp_context()?)
            || self.mtp_full.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        assembly.draft.checkpoint(binding, session)?;
        assembly.owner.validate(binding, self.context, self.max_t)?;
        self.mtp_full = Some(assembly.owner);
        Ok(assembly.draft)
    }
    /// Source-level MTP selection, the `--mtp DIR` branch of generate.cpp
    /// (`mtp.load` ... `mtp.bind`): load the RT directory banks (dense.txt,
    /// dense.bin, experts.bin, nine-name check), build the prompt executor over
    /// those exact retained roles, then bind the native head (optional
    /// draft_vocab subset), the shared scalar/full/ring layout, the coupled
    /// setup and the actor, and install the matching draft session.
    ///
    /// Returns both owners; the draft session is the sole mutator of the
    /// ring, the executor holds the actor.  Any failure releases everything
    /// built so far through the owners' own closure order.
    pub(in crate::qwen_forward) fn select_rt_mtp(
        target: ExecutorTarget<'_, 'ctx>,
        tables: DraftAttachmentTables<'_, 'ctx>,
        load: RtMtpLoad<'_>,
        capacity: usize,
        fused: bool,
    ) -> std::result::Result<(Self, OriginalDraftSession<'ctx>), OriginalMtpLoadError> {
        let ExecutorTarget { weights, session, context } = target;
        let (binding, request) = (weights.binding, load.request);
        let layers_off = binding.layer_count() as usize != binding.dims().layers;
        if !(1..=8).contains(&request.max_t) || request.prompt_capacity != capacity || layers_off {
            return Err(Error::IdentityMismatch.into());
        }
        let retained = Self::load_rt_retained(binding, context, load.directory)?;
        let (shared, max_t) = (retained.clone(), request.max_t);
        let target = ExecutorTarget { weights, session: &mut *session, context };
        let mut executor =
            Self::new_with_mtp_weights(target, shared, tables.embedding, ExecutorSizing { capacity, max_t, fused })?;
        let assembly_target = DraftAttachmentTarget { binding, session: &*session, context };
        let assembly = OriginalMtpFullOwner::assemble_rt(assembly_target, &retained, tables, load)?;
        let draft = executor.install_full_mtp(binding, session, assembly)?;
        Ok((executor, draft))
    }
    /// The retained roles of the Original-literal RT directory bank.
    fn load_rt_retained(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        rt_directory: &std::path::Path,
    ) -> std::result::Result<RetainedOriginalMtpWeights<'ctx>, OriginalMtpLoadError> {
        let bank = context.original_mtp_rt_bank(rt_directory, binding.expert_count() as usize)?;
        let retained = RetainedOriginalMtpWeights::from_rt_bank(binding, context, &bank)?;
        // The bank object is only a loader receipt: every allocation it holds is
        // shared with (or retained alongside) `retained`.
        drop(bank);
        Ok(retained)
    }
    /// The loaded `MtpDrafter` of this executor.  The caller still borrows the
    /// ring through the draft session (`with_pending_ring`,
    /// `with_mtp_transition_ring`), which keeps SessionState as the sole mutable
    /// authority for its snapshot.
    pub(in crate::qwen_forward) fn mtp_actor(
        &mut self,
        binding: &ModelBinding,
    ) -> Result<&mut leleka_cuda_driver::OriginalMtpActor<'ctx>> {
        let (context, max_t) = (self.context, self.max_t);
        self.mtp_full.as_mut().ok_or(Error::IdentityMismatch)?.actor_mut(binding, context, max_t)
    }
    /// generate.cpp `mtp.set_prompt_len(n)`.
    pub(in crate::qwen_forward) fn set_mtp_prompt_len(&mut self, binding: &ModelBinding, n: i64) -> Result<()> {
        self.mtp_actor(binding)?.set_prompt_len(n);
        Ok(())
    }
    /// generate.cpp `mtp.set_max_drafts(S_mtp - 1)`.
    pub(in crate::qwen_forward) fn set_mtp_max_drafts(&mut self, binding: &ModelBinding, k: i32) -> Result<()> {
        self.mtp_actor(binding)?.set_max_drafts(k);
        Ok(())
    }
    /// `MtpDrafter::idle()`: drain its own capture stream, nothing else.
    pub(in crate::qwen_forward) fn mtp_idle(&mut self, binding: &ModelBinding) -> Result<()> {
        self.mtp_actor(binding)?.idle().map_err(driver_error)
    }
    /// End of a request's verifier: release what the MTP drafter bound to that verifier's bank (its cached round
    /// programs read the bank's final-R span and its tail keeps the last staged window), so the bank can close and
    /// the next request's first draft captures against its own bank. See
    /// `OriginalMtpActor::release_verifier_bindings`.
    pub(in crate::qwen_forward) fn mtp_release_verifier(&mut self, binding: &ModelBinding) -> Result<()> {
        self.mtp_actor(binding)?.release_verifier_bindings().map_err(driver_error)
    }
    /// End of a request whose verifier bank is kept for the next one (`LELEKA_DECODE_GRAPH_REUSE`): the drafter keeps
    /// its programs bound to the bank and forgets what belongs to the request. See
    /// `OriginalMtpActor::end_request_keep_bank`.
    pub(in crate::qwen_forward) fn mtp_end_request_keep_bank(&mut self, binding: &ModelBinding) -> Result<()> {
        self.mtp_actor(binding)?.end_request_keep_bank().map_err(driver_error)
    }
    /// `MtpDrafter::device()`.
    pub(in crate::qwen_forward) fn mtp_device(&mut self, binding: &ModelBinding) -> Result<i32> {
        Ok(self.mtp_actor(binding)?.device())
    }
    /// generate.cpp `if (resume > 0 && reread_to <= 0) mtp.kv_restore(resume)`
    /// on the retained ring of the CURRENT, already restored target branch.
    pub(in crate::qwen_forward) fn mtp_kv_restore(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
        upto: i64,
    ) -> Result<()> {
        // a serve that drafts nothing never reads the ring: it stands where the earlier prompt left it, behind the
        // restored target, and there is nothing to bring back
        if draft.is_idle() {
            return Ok(());
        }
        let origin = session.target_origin()?;
        let actor = self.mtp_actor(binding)?;
        draft.with_mtp_current_ring(binding, session, &origin, |ring, prior| {
            actor.kv_restore(ring, prior, upto).map_err(driver_error)
        })
    }
}
