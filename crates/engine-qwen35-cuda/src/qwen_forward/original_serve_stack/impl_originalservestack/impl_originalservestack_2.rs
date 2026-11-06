//! Moved out of the parent module by STRA-338: impl OriginalServeStack.

#[allow(unused_imports)]
use super::*;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// `generate.cpp` startup over the binding: embedding table, native head + embedding, dense weights at
    /// the prompt capacity, the MoE arena cache, the target session, the prompt executor with the MTP
    /// drafter, the prefill arena, and the per-request stages. `shared` is the session's reference to the
    /// very context `context` borrows.
    pub(crate) fn open(
        binding: &'a ModelBinding,
        context: &'ctx Context<'ctx>,
        shared: Rc<Context<'ctx>>,
        config: StackConfig,
    ) -> std::result::Result<Self, ServeFailure> {
        check_open(binding, context, &shared, &config)?;
        let max_cells =
            usize::try_from(super::super::super::contract::serving_cells()).map_err(|_| failure(Error::Overflow))?;
        let Policies { settings, arm_label, arm_order, parked, verifier_max_t, controller } = serve_policies(&config)?;
        let rope = RopeConstants::from_serving_context();
        let blobs = ExpertBlobSizes::from_binding(binding).map_err(at("ExpertBlobSizes::from_binding"))?;
        let formats = expert_formats(binding).map_err(at("expert_formats"))?;
        let layout = prefill_layout_options(config.capacity, max_cells, &blobs);

        let weights = load_weights(binding, context, &config, layout)?;
        let mut session = QwenSession::for_binding_on_shared_device(binding, shared);
        let executor_stage = crate::memory_governor::begin("prompt executor + MTP drafter", Some(context));
        let opened =
            open_executor(binding, context, &config, &weights, &mut session, verifier_max_t, settings.coupled)?;
        let (mut executor, draft) = opened;
        let Weights { output, embedding, kar, dense, mut moe } = weights;
        share_rt_dense_roles(&config, &executor, &mut moe)?;
        vram_note(context, "after prompt executor and draft");
        crate::memory_governor::end(executor_stage, Some(context));
        // generate.cpp: the expert cache is sized after everything else, and the prompt path's own buffers
        // after the cache when it cannot borrow them; without the tier the order is unchanged.
        let tier = config.expert_tier.enabled();
        let mut arena = staged!(
            "prefill arena",
            context,
            if tier {
                None
            } else {
                Some(context.original_prefill_arena(layout).map_err(at("original_prefill_arena"))?)
            }
        );
        vram_note(context, "before cache");
        let history = staged!(
            "penalty history",
            context,
            OriginalNativePenaltyHistory::new(binding, context).map_err(at("OriginalNativePenaltyHistory::new"))?
        );
        let ple_history = context.allocate(PLE_HISTORY_BYTES).map_err(at("ple_history"))?;
        let ple_scratch = context.allocate(PLE_SCRATCH_BYTES).map_err(at("ple_scratch"))?;
        let pool = staged!(
            "CPU expert pool",
            context,
            CpuExpertPool::new(binding, config.cpu_workers).map_err(at("CpuExpertPool::new"))?
        );
        let empty_session = staged!(
            "empty-prompt session checkpoint",
            context,
            executor.checkpoint_session(binding, &mut session).map_err(at("checkpoint_session"))?
        );
        let empty_draft = staged!(
            "empty-prompt draft checkpoint",
            context,
            draft.checkpoint(binding, &session).map_err(at("draft.checkpoint"))?
        );
        let prefix = open_prefix(&config);
        let conversation =
            if prefix.is_some() { None } else { config.conversation.clone().map(ServeConversation::new) };
        let residency = ResidencyState::new(&config.expert_tier);
        report_kernel_selection();
        vram_note(context, "before expert tier");
        let (expert_cache, loan) = open_expert_cache(binding, context, &moe, &config, layout)?;
        vram_note(context, "after expert tier");
        let loan_tiers = loan_ladder(&config, layout, loan, expert_cache.as_ref())?;
        let initial_owners: Vec<Option<(usize, usize)>> = expert_cache
            .as_ref()
            .map(|cache| (0..cache.slots()).map(|slot| cache.slot_owner(slot)).collect())
            .unwrap_or_default();
        if arena.is_none() && loan.is_none() {
            arena = Some(staged!(
                "prefill arena (after the expert tier)",
                context,
                context.original_prefill_arena(layout).map_err(at("original_prefill_arena"))?
            ));
        }
        let this = Self {
            binding,
            context,
            conversation,
            prefix,
            tail_consumed: None,
            reused: 0,
            resume_point: 0,
            full_policy: mtp_full_policy(&rope),
            scalar_policy: mtp_scalar_policy(&rope),
            config,
            settings,
            max_cells,
            rope,
            blobs,
            formats,
            controller,
            parked,
            arm_label,
            arm_order,
            verifier_max_t,
            broken: None,
            empty_session,
            empty_draft,
            history,
            ple_history,
            ple_scratch,
            arena,
            layout,
            expert_cache,
            loan,
            loan_tiers,
            residency,
            initial_owners,
            seed_report: None,
            seed_counts: None,
            refill_pending: false,
            refill_due: false,
            timing: (0.0, 0.0),
            marks: TtftMarks::default(),
            executor,
            draft,
            session,
            pool,
            kar,
            moe,
            dense,
            output,
            embedding,
        };
        this.register_memory_classes();
        crate::memory_governor::post_open();
        log_open_inventory();
        Ok(this)
    }
}
