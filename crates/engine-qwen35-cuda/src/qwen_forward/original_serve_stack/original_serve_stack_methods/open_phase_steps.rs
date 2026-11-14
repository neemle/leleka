//! The steps of `OriginalServeStack::open`: check the model shape, resolve the policies, load the weights (KAR,
//! embedding), in the order `open` runs them. Each step keeps its stage marks, notes and error context.

// Stays a glob on purpose: the file is at the 400-line limit and the explicit list would put it over.
use super::{
    Context, DenseWeightCache, DraftAttachmentTables, DraftAttachmentTarget, Error, ExecutorOpening, ExecutorSizing,
    ExecutorTarget, KarPleCache, LOAN_TIER_ROWS, LoanTier, ModelBinding, MoeWeightCache, NativeHeadDispatch,
    OriginalExpertCache, OriginalMtpFullOwner, OriginalNativeOutput, OriginalPromptEmbedding, OriginalPromptExecutor,
    OriginalServeSettings, OriginalSpecController, PARKED_BYTES_PER_TOKEN, PARKED_STATE_ESTIMATE, PINNED_MODEL,
    PrefillLayoutOptions, PrefixServe, PromptWeights, QwenSession, Rc, RtMtpLoad, ServeFailure, StackBlock,
    StackConfig, StackState, VOCABULARY, at, dbg_el, failure, operator_note, original_serve_residency, prefill_bytes,
    vram_note,
};
use crate::qwen_forward::session::original_prompt::draft::OriginalDraftSession;

/// The window policies of the environment: the live one, the parked arms and the widest window any of them needs.
pub(super) struct Policies {
    pub(super) settings: OriginalServeSettings,
    pub(super) arm_label: String,
    pub(super) arm_order: Vec<String>,
    pub(super) parked: Vec<(String, OriginalServeSettings, OriginalSpecController)>,
    pub(super) verifier_max_t: usize,
    pub(super) controller: OriginalSpecController,
}

/// The weights the stack owns besides the session: native head, embedding table, KAR PLE cache, dense weights, MoE
/// arena.
pub(super) struct Weights<'ctx> {
    pub(super) output: OriginalNativeOutput<'ctx>,
    pub(super) embedding: OriginalPromptEmbedding<'ctx>,
    pub(super) kar: Option<KarPleCache<'ctx>>,
    pub(super) dense: DenseWeightCache<'ctx>,
    pub(super) moe: MoeWeightCache<'ctx>,
}

/// The refusals that precede any allocation: the config, the process-wide KV window, the context identity, the model
/// shape.
pub(super) fn check_open<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    shared: &Rc<Context<'ctx>>,
    config: &StackConfig,
) -> std::result::Result<(), ServeFailure> {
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
    if !std::ptr::eq(context, &**shared) {
        return Err(failure(Error::IdentityMismatch));
    }
    check_model_shape(binding)
}

/// The Original serve stack serves the 48-layer model with its MTP pack only.
fn check_model_shape(binding: &ModelBinding) -> std::result::Result<(), ServeFailure> {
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
    Ok(())
}

/// The window policies the environment names: the first arm is live, the rest are parked with their controllers.
pub(super) fn serve_policies(config: &StackConfig) -> std::result::Result<Policies, ServeFailure> {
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
    Ok(Policies { settings, arm_label, arm_order, parked, verifier_max_t, controller })
}

/// The native head + embedding come first: with LELEKA_PROMPT_EMBED_ALIAS=1 the prompt path's token table aliases the
/// mapped host copy
/// of the native embedding instead of a second copy in VRAM (the two are the same GGUF tensor).
pub(super) fn load_weights<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    config: &StackConfig,
    layout: PrefillLayoutOptions,
) -> std::result::Result<Weights<'ctx>, ServeFailure> {
    vram_note(context, "open begin");
    let output = staged!(
        "native head + embedding",
        context,
        OriginalNativeOutput::load(binding, context, NativeHeadDispatch::default(), true)
            .map_err(at("OriginalNativeOutput::load"))?
    );
    let embedding = staged!("embedding table", context, load_embedding(binding, context, &output)?);
    let kar = staged!("KAR PLE cache", context, load_kar(binding, context)?);
    let dense = staged!(
        "dense weights",
        context,
        DenseWeightCache::new_original_prompt_capacity(binding, context, config.capacity)
            .map_err(at("DenseWeightCache::new_original_prompt_capacity"))?
    );
    let moe = load_moe(binding, context, config, layout)?;
    vram_note(context, "after embedding, output, kar, dense, moe arena");
    Ok(Weights { output, embedding, kar, dense, moe })
}

fn load_kar<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
) -> std::result::Result<Option<KarPleCache<'ctx>>, ServeFailure> {
    Ok(match binding.kar_ple_binding() {
        Some(provider) => Some(KarPleCache::new(context, provider).map_err(at("KarPleCache::new"))?),
        None => None,
    })
}

fn load_embedding<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    output: &OriginalNativeOutput<'ctx>,
) -> std::result::Result<OriginalPromptEmbedding<'ctx>, ServeFailure> {
    Ok(if OriginalPromptEmbedding::alias_enabled() {
        OriginalPromptEmbedding::alias_native(
            binding,
            context,
            output.embedding(binding).map_err(at("OriginalNativeOutput::embedding"))?,
        )
        .map_err(at("OriginalPromptEmbedding::alias_native"))?
    } else {
        OriginalPromptEmbedding::load(binding, context).map_err(at("OriginalPromptEmbedding::load"))?
    })
}

fn load_moe<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    config: &StackConfig,
    layout: PrefillLayoutOptions,
) -> std::result::Result<MoeWeightCache<'ctx>, ServeFailure> {
    let moe = staged!(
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
            "footprint: the pinned MTP pack's expert bank (675 MiB) is not uploaded: the draft layer is loaded from \
             the RT directory and never reads it (LELEKA_FOOTPRINT_LEGACY=1 keeps it)",
        );
    }
    Ok(moe)
}

/// The prompt executor with its MTP drafter: from the RT directory, or the full MTP owner over the pinned pack.
pub(super) fn open_executor<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Context<'ctx>,
    opening: &ExecutorOpening<'_>,
    weights: &Weights<'ctx>,
    session: &mut QwenSession<'ctx>,
) -> std::result::Result<(OriginalPromptExecutor<'ctx>, OriginalDraftSession<'ctx>), ServeFailure> {
    let Weights { output, embedding, dense, .. } = weights;
    let (config, request) = (opening.config, &opening.request);
    Ok(match &config.rt_directory {
        Some(directory) => {
            let target = ExecutorTarget { weights: PromptWeights::new(binding, dense), session, context };
            let load = RtMtpLoad { request, directory };
            OriginalPromptExecutor::select_rt_mtp(
                target,
                DraftAttachmentTables { embedding, output },
                load,
                config.capacity,
                true,
            )
            .map_err(|e| ServeFailure { error: e.error, detail: e.message })?
        }
        None => open_full_mtp_executor(binding, context, session, weights, opening)?,
    })
}

/// The executor over the pinned pack's cache with the full MTP owner installed.
fn open_full_mtp_executor<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Context<'ctx>,
    session: &mut QwenSession<'ctx>,
    weights: &Weights<'ctx>,
    opening: &ExecutorOpening<'_>,
) -> std::result::Result<(OriginalPromptExecutor<'ctx>, OriginalDraftSession<'ctx>), ServeFailure> {
    let Weights { output, embedding, dense, moe, .. } = weights;
    let (capacity, verifier_max_t, request) = (opening.config.capacity, opening.verifier_max_t, &opening.request);
    let target = ExecutorTarget { weights: PromptWeights::new(binding, dense), session: &mut *session, context };
    let sizing = ExecutorSizing { capacity, max_t: verifier_max_t, fused: true };
    let mut executor =
        OriginalPromptExecutor::new(target, moe, embedding, sizing).map_err(at("OriginalPromptExecutor::new"))?;
    let draft_target = DraftAttachmentTarget { binding, session: &*session, context };
    let assembly =
        OriginalMtpFullOwner::assemble(draft_target, moe, DraftAttachmentTables { embedding, output }, request)
            .map_err(|e| ServeFailure { error: e.error, detail: e.message })?;
    let draft = executor.install_full_mtp(binding, session, assembly).map_err(at("install_full_mtp"))?;
    Ok((executor, draft))
}

/// RT-directory draft: the MTP dense roles sit twice in VRAM (this cache's pinned-pack upload and the RT bank's);
/// merge them when proven byte-equal
pub(super) fn share_rt_dense_roles<'ctx>(
    config: &StackConfig,
    executor: &OriginalPromptExecutor<'ctx>,
    moe: &mut MoeWeightCache<'ctx>,
) -> std::result::Result<(), ServeFailure> {
    if config.rt_directory.is_some() && !super::super::super::original_serve_config::legacy_footprint() {
        if let Some(retained) = executor.retained_mtp_weights() {
            let share = moe.share_rt_mtp_dense(retained).map_err(at("share_rt_mtp_dense"))?;
            operator_note(&format!(
                "footprint: MTP dense roles shared with the RT bank (byte-equal): {} shared, {} kept ({} differing), \
                 {:.1} MiB released",
                share.shared,
                share.kept,
                share.differing,
                share.released_bytes as f64 / f64::from(1u32 << 20)
            ));
        }
    }
    Ok(())
}

/// The cross-session prefix cache of the config, sized from the memory governor's budget; `None` when it is off or has
/// no budget.
pub(super) fn open_prefix(config: &StackConfig) -> Option<PrefixServe<StackState, StackBlock>> {
    let prefix_config = config.prefix.as_ref()?;
    let available = crate::conversation::memory::available_memory();
    // the budget comes from the memory governor (what is left above the floors), not from an independent default
    let complement_pending = (config.expert_tier.resident_budget_gib.max(0.0) * (1u64 << 30) as f64) as u64;
    let bytes = crate::memory_governor::resolve_prefix_budget(prefix_config.budget, available, complement_pending)
        .unwrap_or_else(|| prefix_config.resolve_budget(available));
    let mut prefix_config = prefix_config.clone();
    if let Some(g) = leleka_memory::Governor::global() {
        // stop admitting before anything has to be shed: soft floor + reserve (the real CRM session sat 4.4 GiB above
        // a 3 GiB floor)
        prefix_config.memory_floor = prefix_config.memory_floor.max(g.policy().admit_floor());
    }
    let prefix_config = &prefix_config;
    if bytes == 0 {
        operator_note(&format!(
            "prefix cache off (budget {:?}, available host memory {:?} MiB)",
            prefix_config.budget,
            available.map(|b| b >> 20)
        ));
        return None;
    }
    let identity = format!("qwen4exp:{PINNED_MODEL}:kv={:?}:resident={}", config.kv_format, config.kv_resident);
    let clock = config.clock.clone();
    let serve = PrefixServe::new(prefix_config.clone(), config.capacity, bytes, &identity).with_clock(clock);
    note_prefix_on(&serve, bytes, available);
    Some(serve)
}

fn note_prefix_on(serve: &PrefixServe<StackState, StackBlock>, bytes: u64, available: Option<u64>) {
    operator_note(&format!(
        "prefix cache on: block/grid {} tokens, budget {} MiB, state ~{} MiB + {} B per token, \
         host memory available {:?} MiB, namespace {}",
        serve.block_tokens(),
        bytes >> 20,
        PARKED_STATE_ESTIMATE >> 20,
        PARKED_BYTES_PER_TOKEN,
        available.map(|b| b >> 20),
        crate::prefix_cache::summary::hex(serve.namespace())
    ));
}

/// The VRAM expert tier and the number of its last slots the prompt path borrows (`None`: it allocates its own
/// buffers).
pub(super) fn open_expert_cache<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    moe: &MoeWeightCache<'ctx>,
    config: &StackConfig,
    layout: PrefillLayoutOptions,
) -> std::result::Result<(Option<OriginalExpertCache<'ctx>>, Option<usize>), ServeFailure> {
    let mut loan = None;
    let tier_open = staged!(
        "expert tier (VRAM slots + profile fill)",
        context,
        original_serve_residency::open_tier(binding, context, moe, &config.expert_tier, config.capacity)
            .map_err(at("expert tier"))?
    );
    let expert_cache = match tier_open {
        Some((cache, filled)) => {
            if config.expert_tier.prefill_borrow && config.expert_tier.profile.is_some() {
                loan =
                    original_serve_residency::loan_slots(&cache, prefill_bytes(layout).map_err(at("prefill bytes"))?)
                        .map_err(at("expert-cache loan"))?;
            }
            note_expert_cache(&cache, filled, loan);
            note_tier_adaptation(&config.expert_tier);
            Some(cache)
        }
        None => None,
    };
    Ok((expert_cache, loan))
}

/// The tier's adaptation settings on the operator log (an A/B arm that sets them can show the engine got them).
fn note_tier_adaptation(tier: &original_serve_residency::ExpertTierConfig) {
    operator_note(&format!(
        "expert tier adaptation: every {} rounds, up to {} swaps",
        tier.adapt_every, tier.adapt_swaps
    ));
}

fn note_expert_cache(cache: &OriginalExpertCache<'_>, filled: usize, loan: Option<usize>) {
    operator_note(&format!(
        "expert cache {} slots ({:.2} GiB, {}), {filled} filled from the profile; the prompt path {}; \
         GPU experts round differently from the CPU's (bench/results/2026-09-27-cache-parity)",
        cache.slots(),
        cache.bytes() as f64 / f64::from(1u32 << 30),
        if cache.per_layer_admission() { "per layer" } else { "global" },
        match loan {
            Some(k) => format!("borrows its last {k} slots"),
            None => "allocates its own buffers".to_owned(),
        }
    ));
}

/// Smaller loans for smaller chunks (`LELEKA_PREFILL_LOAN_TIERS=1`), ascending by rows; empty when the ladder is off.
pub(super) fn loan_ladder(
    config: &StackConfig,
    layout: PrefillLayoutOptions,
    loan: Option<usize>,
    expert_cache: Option<&OriginalExpertCache<'_>>,
) -> std::result::Result<Vec<LoanTier>, ServeFailure> {
    let mut loan_tiers: Vec<LoanTier> = Vec::new();
    if let (Some(full), Some(cache), true) = (loan, expert_cache, config.loan_tiers) {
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
            note_loan_ladder(&loan_tiers, full, config.capacity);
        }
    }
    Ok(loan_tiers)
}

fn note_loan_ladder(loan_tiers: &[LoanTier], full: usize, capacity: usize) {
    operator_note(&format!(
        "prompt loan ladder: {}, up to {capacity} rows {full} slots",
        loan_tiers.iter().map(|t| format!("up to {} rows {} slots", t.rows, t.slots)).collect::<Vec<_>>().join(", ")
    ));
}

/// The governor's startup log: the inventory of allocation classes and the load ledger.
pub(super) fn log_open_inventory() {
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
}
