//! OriginalServeStack::open: the generate.cpp start-up over the model binding (embedding, native head, dense weights,
//! MoE cache, session, prompt executor with MTP drafter, prefill arena, per-request stages).

use super::{
    Context, CpuExpertPool, DenseWeightCache, DeviceRef, Error, ExecutorOpening, ExpertBlobSizes, GraphReuse,
    KarPleCache, LoanTier, ModelBinding, MoeWeightCache, OriginalDraftCheckpoint, OriginalExpertCache,
    OriginalNativeOutput, OriginalNativePenaltyHistory, OriginalPrefillArena, OriginalPromptEmbedding,
    OriginalPromptExecutor, OriginalServeStack, OriginalSessionCheckpoint, OriginalVerifyExpertFormats,
    Policies, PrefillLayoutOptions, PrefixServe, QwenSession, Rc, ResidencyState,
    RopeConstants, ServeConversation, ServeFailure, StackBlock, StackConfig, StackPoint, StackState, Weights, at,
    check_open, decode_graph_reuse, expert_formats, failure, load_weights, loan_ladder, log_open_inventory,
    mtp_full_policy, mtp_scalar_policy, open_executor, open_expert_cache, open_prefix, operator_text,
    prefill_layout_options, report_kernel_selection, serve_policies, share_rt_dense_roles, vram_note,
};

mod open_phases;
use open_phases::{OpenCtx, load_buffers, load_core, open_tier};
mod assemble;
use assemble::{Assembly, prepare};

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// `generate.cpp` startup over the binding: embedding table, native head + embedding, dense weights at
    /// the prompt capacity, the MoE arena cache, the target session, the prompt executor with the MTP
    /// drafter, the prefill arena, and the per-request stages. `shared` is the session's reference to the
    /// very context `context` borrows.
    pub(crate) fn open(
        binding: &'a ModelBinding,
        context: &'ctx Context<'ctx>,
        shared: Rc<Context<'ctx>>,
        mut config: StackConfig,
    ) -> std::result::Result<Self, ServeFailure> {
        // the KV session is placed first: the whole context on the card when it fits (`kv_window`)
        config.kv_resident = crate::qwen_forward::original_serve_residency::kv_resident_cells(
            binding,
            context,
            &config.expert_tier,
            config.kv_resident,
        )
        .map_err(at("kv window"))?;
        check_open(binding, context, &shared, &config)?;
        let prepared = prepare(binding, &config)?;
        let ctx = OpenCtx { binding, context, config: &config, layout: prepared.layout };
        let verifier = (prepared.policies.verifier_max_t, prepared.policies.settings.coupled);
        let mut core = load_core(&ctx, shared, verifier)?;
        core.draft.set_idle(prepared.policies.settings.max_drafts() == 0);
        let mut buffers = load_buffers(&ctx, &mut core)?;
        let tier = open_tier(&ctx, &core.moe, &mut buffers.arena)?;
        let this = Self::assemble(Assembly { binding, context, config, prepared, core, buffers, tier });
        this.register_memory_classes();
        crate::memory_governor::post_open(&this.config.memory);
        log_open_inventory(&this.config.memory);
        if let Some(line) = decode_graph_reuse::enabled_line(binding.settings().serve.decode_graph_reuse) {
            operator_text(line);
        }
        Ok(this)
    }
}
