//! The steps of `OriginalServeStack::open`: each helper runs one step of the start-up in order, with its stage
//! marks, notes and error context.

use super::{
    Context, CpuExpertPool, DenseWeightCache, DeviceRef, ExecutorOpening, KarPleCache, LoanTier, ModelBinding,
    MoeWeightCache, OriginalDraftCheckpoint, OriginalExpertCache, OriginalNativeOutput, OriginalNativePenaltyHistory,
    OriginalPrefillArena, OriginalPromptEmbedding, OriginalPromptExecutor, OriginalSessionCheckpoint,
    PrefillLayoutOptions, PrefixServe, QwenSession, Rc, ResidencyState,
    ServeConversation, ServeFailure, StackBlock, StackConfig, StackPoint, StackState, Weights, at, load_weights,
    loan_ladder, open_executor, open_expert_cache, open_prefix, report_kernel_selection, share_rt_dense_roles,
    vram_note,
};
use crate::qwen_forward::session::original_prompt::draft::OriginalDraftSession;

/// What every phase of the startup reads: the binding, the context, the configuration and the prompt layout.
pub(super) struct OpenCtx<'x, 'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) config: &'x StackConfig,
    pub(super) layout: PrefillLayoutOptions,
}

/// The session, the prompt executor with its MTP drafter and the weights they run over.
pub(super) struct Core<'ctx> {
    pub(super) executor: OriginalPromptExecutor<'ctx>,
    pub(super) draft: OriginalDraftSession<'ctx>,
    pub(super) session: QwenSession<'ctx>,
    pub(super) kar: Option<KarPleCache<'ctx>>,
    pub(super) moe: MoeWeightCache<'ctx>,
    pub(super) dense: DenseWeightCache<'ctx>,
    pub(super) output: OriginalNativeOutput<'ctx>,
    pub(super) embedding: OriginalPromptEmbedding<'ctx>,
}

/// The prefill arena, the history and scratch buffers, the CPU expert pool and the empty-prompt checkpoints.
pub(super) struct Buffers<'a, 'ctx> {
    pub(super) arena: Option<OriginalPrefillArena<'ctx, 'ctx>>,
    pub(super) history: OriginalNativePenaltyHistory<'ctx>,
    pub(super) ple_history: DeviceRef<'ctx>,
    pub(super) ple_scratch: DeviceRef<'ctx>,
    pub(super) pool: CpuExpertPool<'a>,
    pub(super) empty_session: OriginalSessionCheckpoint<'ctx>,
    pub(super) empty_draft: OriginalDraftCheckpoint,
}

/// The conversation or prefix cache and the VRAM expert tier with its loan ladder.
pub(super) struct TierParts<'ctx> {
    pub(super) conversation: Option<ServeConversation<StackPoint<'ctx>>>,
    pub(super) prefix: Option<PrefixServe<StackState, StackBlock>>,
    pub(super) residency: ResidencyState,
    pub(super) expert_cache: Option<OriginalExpertCache<'ctx>>,
    pub(super) loan: Option<usize>,
    pub(super) loan_tiers: Vec<LoanTier>,
    pub(super) initial_owners: Vec<Option<(usize, usize)>>,
}

/// The weights, the target session and the prompt executor with the MTP drafter; `verifier` is the widest window
/// and whether the policy is coupled.
pub(super) fn load_core<'a, 'ctx>(
    ctx: &OpenCtx<'_, 'a, 'ctx>,
    shared: Rc<Context<'ctx>>,
    verifier: (usize, bool),
) -> std::result::Result<Core<'ctx>, ServeFailure> {
    let (binding, context, config) = (ctx.binding, ctx.context, ctx.config);
    let weights = load_weights(binding, context, config, ctx.layout)?;
    let mut session = QwenSession::for_binding_on_shared_device(binding, shared);
    let executor_stage = crate::memory_governor::begin(&config.memory, "prompt executor + MTP drafter", Some(context));
    let opening = ExecutorOpening::new(config, verifier.0, verifier.1);
    let opened = open_executor(binding, context, &opening, &weights, &mut session)?;
    let (executor, draft) = opened;
    let Weights { output, embedding, kar, dense, mut moe } = weights;
    share_rt_dense_roles(config, &executor, &mut moe, binding.settings())?;
    vram_note(context, "after prompt executor and draft");
    crate::memory_governor::end(executor_stage, Some(context));
    Ok(Core { executor, draft, session, kar, moe, dense, output, embedding })
}

/// The expert cache is sized after everything else, and the prompt path's own buffers after the cache when it cannot
/// borrow them; without the tier the order is unchanged.
pub(super) fn load_buffers<'a, 'ctx>(
    ctx: &OpenCtx<'_, 'a, 'ctx>,
    core: &mut Core<'ctx>,
) -> std::result::Result<Buffers<'a, 'ctx>, ServeFailure> {
    let (binding, context, config) = (ctx.binding, ctx.context, ctx.config);
    let arena = staged!(&config.memory, "prefill arena", context, prefill_arena(ctx)?);
    vram_note(context, "before cache");
    let history = staged!(
        &config.memory,
        "penalty history",
        context,
        OriginalNativePenaltyHistory::new(binding, context).map_err(at("OriginalNativePenaltyHistory::new"))?
    );
    let (ple_history, ple_scratch) = ple_buffers(context)?;
    let pool = staged!(
        &config.memory,
        "CPU expert pool",
        context,
        CpuExpertPool::new(binding, config.cpu_workers).map_err(at("CpuExpertPool::new"))?
    );
    let (empty_session, empty_draft) = empty_checkpoints(ctx, core)?;
    Ok(Buffers { arena, history, ple_history, ple_scratch, pool, empty_session, empty_draft })
}

/// The prompt path's own arena; with the expert tier on it is opened after the tier instead.
fn prefill_arena<'ctx>(
    ctx: &OpenCtx<'_, '_, 'ctx>,
) -> std::result::Result<Option<OriginalPrefillArena<'ctx, 'ctx>>, ServeFailure> {
    if ctx.config.expert_tier.enabled() {
        return Ok(None);
    }
    Ok(Some(ctx.context.original_prefill_arena(ctx.layout).map_err(at("original_prefill_arena"))?))
}

fn ple_buffers<'ctx>(
    context: &'ctx Context<'ctx>,
) -> std::result::Result<(DeviceRef<'ctx>, DeviceRef<'ctx>), ServeFailure> {
    let shape = leleka_cuda_driver::OriginalHcShape::of(context.dims()).map_err(at("ple_shape"))?;
    let ple_history = context.allocate(shape.ple_history_bytes()).map_err(at("ple_history"))?;
    let ple_scratch = context.allocate(shape.ple_scratch_bytes()).map_err(at("ple_scratch"))?;
    Ok((DeviceRef::from_buffer(ple_history), DeviceRef::from_buffer(ple_scratch)))
}

fn empty_checkpoints<'ctx>(
    ctx: &OpenCtx<'_, '_, 'ctx>,
    core: &mut Core<'ctx>,
) -> std::result::Result<(OriginalSessionCheckpoint<'ctx>, OriginalDraftCheckpoint), ServeFailure> {
    let (binding, context, memory) = (ctx.binding, ctx.context, &ctx.config.memory);
    let empty_session = staged!(
        memory,
        "empty-prompt session checkpoint",
        context,
        core.executor.checkpoint_session(binding, &mut core.session).map_err(at("checkpoint_session"))?
    );
    let empty_draft = staged!(
        memory,
        "empty-prompt draft checkpoint",
        context,
        core.draft.checkpoint(binding, &core.session).map_err(at("draft.checkpoint"))?
    );
    Ok((empty_session, empty_draft))
}

/// The prefix or conversation cache, then the VRAM expert tier; the prefill arena is opened here when the tier left it
/// unopened and no loan stands in for it.
pub(super) fn open_tier<'ctx>(
    ctx: &OpenCtx<'_, '_, 'ctx>,
    moe: &MoeWeightCache<'ctx>,
    arena: &mut Option<OriginalPrefillArena<'ctx, 'ctx>>,
) -> std::result::Result<TierParts<'ctx>, ServeFailure> {
    let (binding, context, config, layout) = (ctx.binding, ctx.context, ctx.config, ctx.layout);
    let prefix = open_prefix(config, binding.serving().kernel_set.id, binding.dims().qsa_layers());
    let conversation = if prefix.is_some() { None } else { config.conversation.clone().map(ServeConversation::new) };
    let residency = ResidencyState::new(&config.expert_tier, &binding.settings().memory, binding.routed_shape());
    report_kernel_selection();
    vram_note(context, "before expert tier");
    let (expert_cache, loan) = open_expert_cache(binding, context, moe, config, layout)?;
    vram_note(context, "after expert tier");
    let loan_tiers = loan_ladder(config, layout, loan, expert_cache.as_ref())?;
    let initial_owners: Vec<Option<(usize, usize)>> = expert_cache
        .as_ref()
        .map(|cache| (0..cache.slots()).map(|slot| cache.slot_owner(slot)).collect())
        .unwrap_or_default();
    if arena.is_none() && loan.is_none() {
        *arena = Some(staged!(
            &config.memory,
            "prefill arena (after the expert tier)",
            context,
            context.original_prefill_arena(layout).map_err(at("original_prefill_arena"))?
        ));
    }
    Ok(TierParts { conversation, prefix, residency, expert_cache, loan, loan_tiers, initial_owners })
}
