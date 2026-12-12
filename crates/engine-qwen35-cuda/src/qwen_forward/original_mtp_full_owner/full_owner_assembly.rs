//! Assembly of the full MTP draft owner: the startup byte reserve, and the load from an RT directory or from the
//! pinned pack held by the MoE cache. Follows the source order: load meter and native head, checked plan, optional
//! draft head, shared drafter, then the actor that adopts drafter, ring and weights; a failed step closes everything
//! built so far.

use super::{
    AdoptParts, Context, DraftAttachmentTables, DraftAttachmentTarget, Error, ModelBinding, MoeWeightCache,
    MtpHeadSources, MtpOriginalInt8, OriginalDraftSession, OriginalMtpActor, OriginalMtpDraftHead, OriginalMtpDrafter,
    OriginalMtpFullAssembly, OriginalMtpFullOwner, OriginalMtpLoadError, OriginalMtpLoadMeter, OriginalMtpLoadPlan,
    OriginalMtpRequest, OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix, OriginalNativeOutput,
    OriginalPromptEmbedding, Path, PreparedLoad, QwenSession, Rc, Result, RetainedOriginalMtpWeights, RtMtpLoad,
    capture_of, driver_error, plan_error,
};

impl<'ctx> OriginalMtpFullOwner<'ctx> {
    /// `bind_bytes` for the startup reserve (generate.cpp `mtp.bind_bytes(...)`):
    /// computed from the real native head and the RT directory, before any
    /// device bank exists.
    pub(in crate::qwen_forward) fn bind_reserve(
        binding: &ModelBinding,
        context: &Context<'_>,
        output: &OriginalNativeOutput<'ctx>,
        request: &OriginalMtpRequest,
        rt_directory: &Path,
    ) -> Result<u64> {
        let head = output.mtp_head(binding)?;
        let capture = capture_of(binding, context, request, head.vocabulary());
        let row_bytes = leleka_cuda_driver::native_head_row_bytes(head.kind(), head.columns())
            .map_err(|_| Error::InvalidDimension)?;
        leleka_cuda_driver::original_mtp_bind_reserve(
            &capture,
            leleka_cuda_driver::original_mtp_draft_vocab_bytes(rt_directory),
            row_bytes as u64,
        )
        .map_err(|e| plan_error(e).error)
    }

    /// Literal `MtpDrafter::load` + `bind` from an RT directory.  The caller
    /// has already loaded the bank into `retained` (`Context::original_mtp_rt_bank`
    /// then `RetainedOriginalMtpWeights::from_rt_bank`); `rt_directory` is read
    /// again here only for the optional `draft_vocab.bin`, exactly where
    /// `bind` reads it.
    pub(in crate::qwen_forward) fn assemble_rt(
        target: DraftAttachmentTarget<'_, 'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
        tables: DraftAttachmentTables<'_, 'ctx>,
        load: RtMtpLoad<'_>,
    ) -> std::result::Result<OriginalMtpFullAssembly<'ctx>, OriginalMtpLoadError> {
        Self::assemble_core(target, retained, tables, load.request, Some(load.directory))
    }

    /// Same assembly over the digest-pinned pack held by the MoE cache (no RT
    /// directory, hence no draft-vocab subset).
    pub(in crate::qwen_forward) fn assemble(
        target: DraftAttachmentTarget<'_, 'ctx>,
        moe: &MoeWeightCache<'ctx>,
        tables: DraftAttachmentTables<'_, 'ctx>,
        request: &OriginalMtpRequest,
    ) -> std::result::Result<OriginalMtpFullAssembly<'ctx>, OriginalMtpLoadError> {
        // Source keeps all MTP roles immutable for the life of cached graphs.
        let retained = moe.retain_original_mtp_weights(target.binding, target.context)?;
        Self::assemble_core(target, &retained, tables, request, None)
    }

    pub(super) fn assemble_core(
        target: DraftAttachmentTarget<'_, 'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
        tables: DraftAttachmentTables<'_, 'ctx>,
        request: &OriginalMtpRequest,
        rt_directory: Option<&Path>,
    ) -> std::result::Result<OriginalMtpFullAssembly<'ctx>, OriginalMtpLoadError> {
        let DraftAttachmentTarget { binding, session, context } = target;
        let DraftAttachmentTables { embedding, output } = tables;
        Self::admit_core(binding, session, context, request)?;
        let prepared = Self::prepare_load(binding, context, (retained, output), (request, rt_directory))?;
        let weights = Self::retained_weights(binding, context, (retained, embedding), &prepared)?;
        // This returns exactly one main arena and mapped records shared by
        // scalar prefill and full forward, plus the matching physical KV ring.
        let shape = (request.max_t, request.prompt_capacity, prepared.coupled_layout);
        let (ring, drafter) = Self::shared_drafter(context, &weights, shape)?;
        let (actor, ring) = Self::adopt_actor(context, prepared, (drafter, ring, weights), retained)?;
        let draft = match OriginalDraftSession::from_original_ring(binding, session, context, ring) {
            Ok(value) => value,
            Err(primary) => {
                let _ = actor.close();
                return Err(primary.into());
            }
        };
        let owner =
            Self { binding: binding.identity(), context, actor: Some(actor), max_t: request.max_t, failed: false };
        Ok(OriginalMtpFullAssembly { draft, owner })
    }
    pub(super) fn admit_core(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        request: &OriginalMtpRequest,
    ) -> std::result::Result<(), OriginalMtpLoadError> {
        let (max_t, prompt_capacity) = (request.max_t, request.prompt_capacity);
        if binding.layer_count() != binding.serving().trunk_layers()
            || !(1..=8).contains(&max_t)
            || !(1..=8192).contains(&prompt_capacity)
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch.into());
        }
        Ok(())
    }
    /// The load meter, the native head, the checked plan and the optional draft head, in source order.
    pub(super) fn prepare_load(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        (retained, output): (&RetainedOriginalMtpWeights<'ctx>, &OriginalNativeOutput<'ctx>),
        (request, rt_directory): (&OriginalMtpRequest, Option<&Path>),
    ) -> std::result::Result<PreparedLoad<'ctx>, OriginalMtpLoadError> {
        // Fresh ledger window: the bank's own bytes are added by `finish`.
        let meter = OriginalMtpLoadMeter::start(context);
        let head = output.mtp_head(binding)?;
        // geometry/session/device capture -> checked plan (refuses what the
        // retained owners cannot represent instead of planning around it)
        let capture = capture_of(binding, context, request, head.vocabulary());
        let plan = OriginalMtpLoadPlan::new(capture, retained.dense_file_bytes()).map_err(plan_error)?;
        // ---- bind: optional draft head (needs the main head's weights)
        let draft_head: Option<OriginalMtpDraftHead<'ctx>> = match rt_directory {
            Some(directory) => {
                let weights = head.weights();
                context.original_mtp_draft_head(directory, head.main_head(&weights))?
            }
            None => None,
        };
        let subset = draft_head.as_ref().map(|h| h.count() as u64);
        let coupled_layout = plan.coupled_layout(subset).map_err(plan_error)?;
        Ok(PreparedLoad { meter, head, plan, draft_head, coupled_layout })
    }
    pub(super) fn retained_weights(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        (retained, embedding): (&RetainedOriginalMtpWeights<'ctx>, &OriginalPromptEmbedding<'ctx>),
        prepared: &PreparedLoad<'ctx>,
    ) -> std::result::Result<Rc<OriginalMtpRetainedFullWeights<'ctx>>, OriginalMtpLoadError> {
        let head = &prepared.head;
        let scalar = retained.scalar_prefill_weights(binding, context, embedding)?;
        let prefix = Rc::new(OriginalMtpRetainedPrefix::from_scalar(scalar).map_err(driver_error)?);
        let heads = MtpHeadSources { native: head, draft: prepared.draft_head.as_ref() };
        Ok(retained.full_forward_weights(binding, context, prefix, heads)?)
    }
    pub(super) fn shared_drafter(
        context: &'ctx Context<'ctx>,
        weights: &Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        (max_t, prompt_capacity, coupled_layout): (usize, usize, bool),
    ) -> std::result::Result<(MtpOriginalInt8<'ctx>, OriginalMtpDrafter<'ctx>), OriginalMtpLoadError> {
        let (ring, scalar, full) = context
            .original_mtp_shared_layout_with_ring(Rc::clone(weights), max_t, prompt_capacity, coupled_layout)
            .map_err(driver_error)?;
        match OriginalMtpDrafter::new(full, scalar) {
            Ok(drafter) => Ok((ring, drafter)),
            Err(primary) => {
                let close = ring.close().map_err(driver_error);
                Err(match close {
                    Err(cleanup) => cleanup,
                    Ok(()) => driver_error(primary),
                }
                .into())
            }
        }
    }
    /// Meters the finished load and adopts drafter, ring and weights into the actor; the failure paths close what
    /// exists.
    pub(super) fn adopt_actor(
        context: &'ctx Context<'ctx>,
        prepared: PreparedLoad<'ctx>,
        (drafter, ring, weights): AdoptParts<'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
    ) -> std::result::Result<(OriginalMtpActor<'ctx>, MtpOriginalInt8<'ctx>), OriginalMtpLoadError> {
        let PreparedLoad { meter, plan, draft_head, .. } = prepared;
        let evidence = match meter.finish(context, draft_head.as_ref(), retained.loaded_bytes()) {
            Ok(value) => value,
            Err(primary) => {
                let _ = drafter.close();
                let _ = ring.close();
                return Err(primary.into());
            }
        };
        let parts = leleka_cuda_driver::OriginalMtpLoadedParts { drafter, ring: &ring, weights };
        match OriginalMtpActor::adopt(context, plan, parts, evidence) {
            Ok(actor) => Ok((actor, ring)),
            Err(primary) => {
                let _ = ring.close();
                Err(primary.into())
            }
        }
    }
}
