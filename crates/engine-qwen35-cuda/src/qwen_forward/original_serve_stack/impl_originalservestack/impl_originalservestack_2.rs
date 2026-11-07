//! Moved out of the parent module by STRA-338: impl OriginalServeStack.

#[allow(unused_imports)]
use super::*;

#[path = "impl_originalservestack_2/open_phases.rs"]
mod open_phases;
use open_phases::{OpenCtx, load_buffers, load_core, open_tier};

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

        let ctx = OpenCtx { binding, context, config: &config, layout };
        let mut core = load_core(&ctx, shared, (verifier_max_t, settings.coupled))?;
        let mut buffers = load_buffers(&ctx, &mut core)?;
        let tier = open_tier(&ctx, &core.moe, &mut buffers.arena)?;
        let this = Self {
            binding,
            context,
            conversation: tier.conversation,
            prefix: tier.prefix,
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
            empty_session: buffers.empty_session,
            empty_draft: buffers.empty_draft,
            history: buffers.history,
            ple_history: buffers.ple_history,
            ple_scratch: buffers.ple_scratch,
            arena: buffers.arena,
            layout,
            expert_cache: tier.expert_cache,
            loan: tier.loan,
            loan_tiers: tier.loan_tiers,
            residency: tier.residency,
            initial_owners: tier.initial_owners,
            seed_report: None,
            seed_counts: None,
            refill_pending: false,
            refill_due: false,
            timing: (0.0, 0.0),
            marks: TtftMarks::default(),
            executor: core.executor,
            draft: core.draft,
            session: core.session,
            pool: buffers.pool,
            kar: core.kar,
            moe: core.moe,
            dense: core.dense,
            output: core.output,
            embedding: core.embedding,
        };
        this.register_memory_classes();
        crate::memory_governor::post_open();
        log_open_inventory();
        Ok(this)
    }
}
