//! The caches `open` sizes from what the host has: the cross-session prefix cache (budget from the memory governor),
//! the VRAM expert tier with its loan ladder, and the governor's startup inventory log.

use crate::qwen_forward::contract::Stage;
use crate::qwen_forward::original_serve_stack::PrefixConfig;
use crate::qwen_forward::original_serve_residency::{CacheCover, PlacementRequest};

use super::{
    Context, Error, LOAN_TIER_ROWS, LoanTier, ModelBinding, MoeWeightCache, OriginalExpertCache,
    PARKED_STATE_ESTIMATE, PINNED_MODEL, PrefillLayoutOptions, PrefixServe, ServeFailure, StackBlock, StackConfig,
    StackState, at, operator_note, original_serve_residency, parked_bytes_per_token, prefill_bytes,
};

/// The cross-session prefix cache of the config, sized from the memory governor's budget; `None` when it is off or has
/// no budget.
pub(super) fn open_prefix(
    config: &StackConfig,
    kernel_set: &str,
    qsa_layers: usize,
) -> Option<PrefixServe<StackState, StackBlock>> {
    let prefix_config = config.prefix.as_ref()?;
    let available = crate::conversation::memory::available_memory(&config.memory);
    let bytes = prefix_budget(config, prefix_config, available);
    let prefix_config = &governed_floor(prefix_config, &config.memory);
    if bytes == 0 {
        operator_note(&format!(
            "prefix cache off (budget {:?}, available host memory {:?} MiB)",
            prefix_config.budget,
            available.map(|b| b >> 20)
        ));
        return None;
    }
    let identity = prefix_identity(config, kernel_set);
    let clock = config.clock.clone();
    let serve = PrefixServe::new(prefix_config.clone(), config.capacity, bytes, &identity)
        .with_clock(clock)
        .with_memory(config.memory.clone());
    note_prefix_on(&serve, bytes, available, parked_bytes_per_token(qsa_layers));
    Some(serve)
}

/// The namespace of the parked blocks: the model, then the K/V form they hold. Flash-Next keeps the digest of its
/// pinned first shard; another kernel set is named by its id, which does not tell two files of one model apart.
fn prefix_identity(config: &StackConfig, kernel_set: &str) -> String {
    let model = if kernel_set == leleka_cuda_driver::FLASH_NEXT.id { PINNED_MODEL } else { kernel_set };
    format!("qwen4exp:{model}:kv={:?}:resident={}", config.kv_format, config.kv_resident)
}

/// The budget comes from the memory governor (what is left above the floors), not from an independent default.
fn prefix_budget(config: &StackConfig, prefix_config: &PrefixConfig, available: Option<u64>) -> u64 {
    let complement_pending = (config.expert_tier.resident_budget_gib.max(0.0) * (1u64 << 30) as f64) as u64;
    let memory = &config.memory;
    crate::memory_governor::resolve_prefix_budget(memory, prefix_config.budget, available, complement_pending)
        .unwrap_or_else(|| prefix_config.resolve_budget(available))
}

/// The prefix config with the floor the governor sets: stop admitting before anything has to be shed, at the soft
/// floor + reserve (the real CRM session sat 4.4 GiB above a 3 GiB floor).
fn governed_floor(prefix_config: &PrefixConfig, memory: &leleka_memory::MemoryServices) -> PrefixConfig {
    let mut prefix_config = prefix_config.clone();
    if let Some(g) = memory.governor() {
        prefix_config.memory_floor = prefix_config.memory_floor.max(g.policy().admit_floor());
    }
    prefix_config
}

fn note_prefix_on(serve: &PrefixServe<StackState, StackBlock>, bytes: u64, available: Option<u64>, per_token: usize) {
    operator_note(&format!(
        "prefix cache on: block/grid {} tokens, budget {} MiB, state ~{} MiB + {} B per token, \
         host memory available {:?} MiB, namespace {}",
        serve.block_tokens(),
        bytes >> 20,
        PARKED_STATE_ESTIMATE >> 20,
        per_token,
        available.map(|b| b >> 20),
        crate::prefix_cache::summary::hex(serve.namespace())
    ));
}

/// What the KV session costs per token of the context at int8 (`KV_CELL_BYTES` per cell and layer on the host, the
/// prompt staging pool and the page tables in VRAM), derived from the footprint of the serving geometry the session
/// was opened with, and the VRAM it holds already.
fn placement_request(
    binding: &ModelBinding,
    config: &StackConfig,
    prompt_tail_bytes: usize,
) -> std::result::Result<PlacementRequest, ServeFailure> {
    let (serving, layers) = (binding.serving().geometry, binding.dims().qsa_layers() as u64);
    let footprint = config.kv_footprint(serving, layers as usize).ok_or(Error::InvalidDimension).map_err(at("kv"))?;
    Ok(PlacementRequest {
        prompt_tail_bytes,
        kv: original_serve_residency::kv_spec(&footprint, layers),
        kv_placed_bytes: (footprint.vram_bytes + footprint.stage_bytes) as u64,
        context_tokens: serving.cells() as u64,
    })
}

/// The slots the prompt path borrows. Only a ranked cache lends: a profile ranks the experts, and so does the
/// computed placement (`filled` of it).
fn prompt_loan(
    cache: &OriginalExpertCache<'_>,
    config: &StackConfig,
    filled: usize,
    prompt_bytes: usize,
) -> std::result::Result<Option<usize>, ServeFailure> {
    let ranked = config.expert_tier.profile.is_some() || filled > 0;
    if !(config.expert_tier.prefill_borrow && ranked) {
        return Ok(None);
    }
    original_serve_residency::loan_slots(cache, prompt_bytes).map_err(at("expert-cache loan"))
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
    // the prompt path's working bytes: the empty tail a computed placement keeps for its loan
    let prompt_bytes = prefill_bytes(layout).map_err(at("prefill bytes"))?;
    let tail_bytes = if config.expert_tier.prefill_borrow { prompt_bytes } else { 0 };
    let request = placement_request(binding, config, tail_bytes)?;
    let expert_cache = match open_tier_staged(binding, context, moe, (config, request))? {
        Some((cache, filled)) => {
            loan = prompt_loan(&cache, config, filled, prompt_bytes)?;
            note_expert_cache(&cache, filled, loan);
            note_tier_adaptation(&config.expert_tier);
            Some(cache)
        }
        None => None,
    };
    require_servable(binding, config, expert_cache.as_ref())?;
    Ok((expert_cache, loan))
}

/// Refuses by name a tier that cannot serve a model without CPU expert kernels (`ExpertTierConfig::refusal`).
fn require_servable(
    binding: &ModelBinding,
    config: &StackConfig,
    cache: Option<&OriginalExpertCache<'_>>,
) -> std::result::Result<(), ServeFailure> {
    let cover = match cache {
        None => CacheCover::Absent,
        Some(cache) if cache.admits_every_expert() => CacheCover::EveryExpert,
        Some(_) => CacheCover::SomeExperts,
    };
    let memory = &binding.settings().memory;
    match config.expert_tier.refusal(binding.serving().kernel_set, memory, cover) {
        None => Ok(()),
        Some(why) => Err(ServeFailure { error: Error::Unsupported(Stage::MoeExpert), detail: Some(why) }),
    }
}

/// The tier's adaptation settings on the operator log (an A/B arm that sets them can show the engine got them).
/// The tier's cache with its profile fill, as one measured opening step.
fn open_tier_staged<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    moe: &MoeWeightCache<'ctx>,
    (config, request): (&StackConfig, PlacementRequest),
) -> std::result::Result<Option<(OriginalExpertCache<'ctx>, usize)>, ServeFailure> {
    let tier = (&config.expert_tier, config.capacity, request);
    Ok(staged!(
        &config.memory,
        "expert tier (VRAM slots + profile fill)",
        context,
        original_serve_residency::open_tier(binding, context, moe, tier, &config.memory).map_err(at("expert tier"))?
    ))
}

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
pub(super) fn log_open_inventory(memory: &leleka_memory::MemoryServices) {
    if let Some(governor) = memory.governor() {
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
