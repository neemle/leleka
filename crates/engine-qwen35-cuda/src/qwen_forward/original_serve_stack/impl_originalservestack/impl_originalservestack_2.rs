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
        crate::bringup_trace!("DBG[{:.0}s] OriginalServeStack::open begin", dbg_el());
        config.validate().map_err(at("config.validate"))?;
        // generate.cpp: qsa_set_kv_resident before any QSA state exists (every streamed owner sizes from it)
        leleka_cuda_driver::configure_kv_resident(config.kv_resident).map_err(|_| ServeFailure {
            error: Error::InvalidDimension,
            detail: Some(format!(
                "--kv-resident {}: the process already serves another resident KV window",
                config.kv_resident
            )),
        })?;
        if let Some(footprint) = config.kv_footprint() {
            operator_note(&footprint.to_string());
        }
        if !std::ptr::eq(context, &*shared) {
            return Err(failure(Error::IdentityMismatch));
        }
        if binding.layer_count() != 48 {
            return Err(ServeFailure {
                error: Error::IdentityMismatch,
                detail: Some("the Original serve stack serves the 48-layer model only".to_owned()),
            });
        }
        if !binding.has_mtp() {
            return Err(ServeFailure {
                error: Error::Unsupported(super::super::super::contract::Stage::Session),
                detail: Some(
                    "the binding carries no MTP pack: the Original serve loop drafts with the MTP layer".to_owned(),
                ),
            });
        }
        let max_cells =
            usize::try_from(super::super::super::contract::serving_cells()).map_err(|_| failure(Error::Overflow))?;
        let env = crate::settings::process().env();
        let mut settings = OriginalServeSettings::from_environment(config.max_context, VOCABULARY, config.coupled, env);
        let mut arm_label = String::from("env");
        let arm_order: Vec<String> =
            OriginalServeSettings::arms_from_environment(config.max_context, VOCABULARY, config.coupled, env)
                .into_iter()
                .map(|(l, _)| l)
                .collect();
        let mut parked = Vec::new();
        let arms = OriginalServeSettings::arms_from_environment(config.max_context, VOCABULARY, config.coupled, env);
        let verifier_max_t = arms.iter().map(|(_, s)| s.max_t).chain([settings.max_t]).max().unwrap_or(settings.max_t);
        if let Some(((label, first), rest)) = arms.split_first() {
            settings = *first;
            arm_label = label.clone();
            for (label, s) in rest {
                parked.push((label.clone(), *s, s.controller().map_err(at("settings.controller"))?));
            }
        }
        let controller = settings.controller().map_err(at("settings.controller"))?;
        let rope = RopeConstants::from_serving_context();
        let blobs = ExpertBlobSizes::from_binding(binding).map_err(at("ExpertBlobSizes::from_binding"))?;
        let formats = expert_formats(binding).map_err(at("expert_formats"))?;
        let layout = prefill_layout_options(config.capacity, max_cells, &blobs);

        vram_note(context, "open begin");
        // The native head + embedding come first: with LELEKA_PROMPT_EMBED_ALIAS=1 the prompt path's token table aliases the mapped host copy
        // of the native embedding instead of a second copy in VRAM (the two are the same GGUF tensor).
        let output = staged!(
            "native head + embedding",
            context,
            OriginalNativeOutput::load(binding, context, NativeHeadDispatch::default(), true)
                .map_err(at("OriginalNativeOutput::load"))?
        );
        let embedding = staged!(
            "embedding table",
            context,
            if OriginalPromptEmbedding::alias_enabled() {
                OriginalPromptEmbedding::alias_native(
                    binding,
                    context,
                    output.embedding(binding).map_err(at("OriginalNativeOutput::embedding"))?,
                )
                .map_err(at("OriginalPromptEmbedding::alias_native"))?
            } else {
                OriginalPromptEmbedding::load(binding, context).map_err(at("OriginalPromptEmbedding::load"))?
            }
        );
        let kar = staged!(
            "KAR PLE cache",
            context,
            match binding.kar_ple_binding() {
                Some(provider) => Some(KarPleCache::new(context, provider).map_err(at("KarPleCache::new"))?),
                None => None,
            }
        );
        let dense = staged!(
            "dense weights",
            context,
            DenseWeightCache::new_original_prompt_capacity(binding, context, config.capacity)
                .map_err(at("DenseWeightCache::new_original_prompt_capacity"))?
        );
        let mut moe = staged!(
            "MoE arena cache",
            context,
            MoeWeightCache::new_original_prompt_arena(
                binding,
                context,
                layout,
                super::super::super::original_serve_config::mtp_pack_experts_needed(config.rt_directory.is_some())
            )
            .map_err(at("MoeWeightCache::new_original_prompt_arena"))?
        );
        if !super::super::super::original_serve_config::mtp_pack_experts_needed(config.rt_directory.is_some()) {
            operator_note(
                "footprint: the pinned MTP pack's expert bank (675 MiB) is not uploaded: the draft layer is loaded from the RT directory and never reads it (LELEKA_FOOTPRINT_LEGACY=1 keeps it)",
            );
        }
        vram_note(context, "after embedding, output, kar, dense, moe arena");
        let mut session = QwenSession::for_binding_on_shared_device(binding, shared);
        let request =
            OriginalMtpRequest::ring_int8(verifier_max_t, config.capacity, settings.coupled, MTP_RESIDENT_CELLS);
        let executor_stage = crate::memory_governor::begin("prompt executor + MTP drafter", Some(context));
        let (executor, draft) = match &config.rt_directory {
            Some(directory) => OriginalPromptExecutor::select_rt_mtp(
                binding,
                &dense,
                &mut session,
                context,
                &embedding,
                &output,
                directory,
                config.capacity,
                true,
                &request,
            )
            .map_err(|e| ServeFailure { error: e.error, detail: e.message })?,
            None => {
                let mut executor = OriginalPromptExecutor::new(
                    binding,
                    &dense,
                    &mut session,
                    context,
                    &moe,
                    &embedding,
                    config.capacity,
                    verifier_max_t,
                    true,
                )
                .map_err(at("OriginalPromptExecutor::new"))?;
                let assembly =
                    OriginalMtpFullOwner::assemble(binding, &session, context, &moe, &embedding, &output, &request)
                        .map_err(|e| ServeFailure { error: e.error, detail: e.message })?;
                let draft = executor.install_full_mtp(binding, &session, assembly).map_err(at("install_full_mtp"))?;
                (executor, draft)
            }
        };
        // RT-directory draft: the MTP dense roles sit twice in VRAM (this cache's pinned-pack upload and the RT bank's); merge them when proven byte-equal
        if config.rt_directory.is_some() && !super::super::super::original_serve_config::legacy_footprint() {
            if let Some(retained) = executor.retained_mtp_weights() {
                let share = moe.share_rt_mtp_dense(retained).map_err(at("share_rt_mtp_dense"))?;
                operator_note(&format!(
                    "footprint: MTP dense roles shared with the RT bank (byte-equal): {} shared, {} kept ({} differing), {:.1} MiB released",
                    share.shared,
                    share.kept,
                    share.differing,
                    share.released_bytes as f64 / f64::from(1u32 << 20)
                ));
            }
        }
        vram_note(context, "after prompt executor and draft");
        let mut executor = executor;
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
        let prefix = match &config.prefix {
            Some(prefix_config) => {
                let available = crate::conversation::memory::available_memory();
                // the budget comes from the memory governor (what is left above the floors), not from an independent default
                let complement_pending = (config.expert_tier.resident_budget_gib.max(0.0) * (1u64 << 30) as f64) as u64;
                let bytes =
                    crate::memory_governor::resolve_prefix_budget(prefix_config.budget, available, complement_pending)
                        .unwrap_or_else(|| prefix_config.resolve_budget(available));
                let mut prefix_config = prefix_config.clone();
                if let Some(g) = leleka_memory::Governor::global() {
                    // stop admitting before anything has to be shed: soft floor + reserve (the real CRM session sat 4.4 GiB above a 3 GiB floor)
                    prefix_config.memory_floor = prefix_config.memory_floor.max(g.policy().admit_floor());
                }
                let prefix_config = &prefix_config;
                if bytes == 0 {
                    operator_note(&format!(
                        "prefix cache off (budget {:?}, available host memory {:?} MiB)",
                        prefix_config.budget,
                        available.map(|b| b >> 20)
                    ));
                    None
                } else {
                    let identity =
                        format!("qwen4exp:{PINNED_MODEL}:kv={:?}:resident={}", config.kv_format, config.kv_resident);
                    let clock = config.clock.clone();
                    let serve =
                        PrefixServe::new(prefix_config.clone(), config.capacity, bytes, &identity).with_clock(clock);
                    operator_note(&format!(
                        "prefix cache on: block/grid {} tokens, budget {} MiB, state ~{} MiB + {} B per token, host memory available {:?} MiB, namespace {}",
                        serve.block_tokens(),
                        bytes >> 20,
                        PARKED_STATE_ESTIMATE >> 20,
                        PARKED_BYTES_PER_TOKEN,
                        available.map(|b| b >> 20),
                        crate::prefix_cache::summary::hex(serve.namespace())
                    ));
                    Some(serve)
                }
            }
            None => None,
        };
        let conversation =
            if prefix.is_some() { None } else { config.conversation.clone().map(ServeConversation::new) };
        let residency = ResidencyState::new(&config.expert_tier);
        report_kernel_selection();
        vram_note(context, "before expert tier");
        let mut loan = None;
        let tier_open = staged!(
            "expert tier (VRAM slots + profile fill)",
            context,
            original_serve_residency::open_tier(binding, context, &moe, &config.expert_tier, config.capacity)
                .map_err(at("expert tier"))?
        );
        let expert_cache = match tier_open {
            Some((cache, filled)) => {
                if config.expert_tier.prefill_borrow && config.expert_tier.profile.is_some() {
                    loan = original_serve_residency::loan_slots(
                        &cache,
                        prefill_bytes(layout).map_err(at("prefill bytes"))?,
                    )
                    .map_err(at("expert-cache loan"))?;
                }
                operator_note(&format!(
                    "expert cache {} slots ({:.2} GiB, {}), {filled} filled from the profile; the prompt path {}; GPU experts round differently from the CPU's (bench/results/2026-09-27-cache-parity)",
                    cache.slots(),
                    cache.bytes() as f64 / f64::from(1u32 << 30),
                    if cache.per_layer_admission() { "per layer" } else { "global" },
                    match loan {
                        Some(k) => format!("borrows its last {k} slots"),
                        None => "allocates its own buffers".to_owned(),
                    }
                ));
                Some(cache)
            }
            None => None,
        };
        vram_note(context, "after expert tier");
        let mut loan_tiers: Vec<LoanTier> = Vec::new();
        if let (Some(full), Some(cache), true) = (loan, expert_cache.as_ref(), config.loan_tiers) {
            for rows in LOAN_TIER_ROWS.into_iter().filter(|&r| r < config.capacity) {
                let tier_layout = PrefillLayoutOptions { capacity: rows, ..layout };
                let slots = original_serve_residency::loan_slots(
                    cache,
                    prefill_bytes(tier_layout).map_err(at("prefill bytes (tier)"))?,
                )
                .map_err(at("expert-cache loan (tier)"))?;
                if let Some(slots) = slots.filter(|&s| s < full && loan_tiers.last().is_none_or(|t| s > t.slots)) {
                    loan_tiers.push(LoanTier { rows, layout: tier_layout, slots });
                }
            }
            if !loan_tiers.is_empty() {
                operator_note(&format!(
                    "prompt loan ladder: {}, up to {} rows {full} slots",
                    loan_tiers
                        .iter()
                        .map(|t| format!("up to {} rows {} slots", t.rows, t.slots))
                        .collect::<Vec<_>>()
                        .join(", "),
                    config.capacity
                ));
            }
        }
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
        if let Some(governor) = leleka_memory::Governor::global() {
            governor.log(&format!(
                "stack open; inventory of allocation classes (accounted by their owners):
{}",
                governor.inventory().table()
            ));
            governor.log(&format!(
                "load ledger (measured: kernel and driver deltas per opening step):
{}",
                governor.ledger().table()
            ));
            governor.publish();
        }
        Ok(this)
    }
}
