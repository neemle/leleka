//! Functions: `open_tier`, `fill_and_pin`, `read_profile`, `warn_decode_headroom` and 15 more.
//! Split out of `original_serve_residency` to keep its files under the line limit.

#[cfg(not(target_os = "linux"))]
use super::MappedExpertBank;
use super::full_residency;
use super::{
    Context, Error, ExpertTierConfig, LOAN_FLOOR, ModelBinding, MoeWeightCache, OriginalCacheOptions,
    OriginalExpertCache, OriginalRankedExperts, Rc, ResidentExpertBankSpan, Result, SpanCache, VANILLA_FREE_FLOOR_MIB,
    VERIFIER_ASSEMBLY_MIB, driver_error, original_cache_startup,
};
use leleka_cuda_driver::RefillBatchOptions;
use leleka_memory::MemoryServices;

/// generate.cpp startup of the tier for the serve stack: size and open the cache after every other owner,
/// fill it from the profile through the registered bank (blocking, rank order; per-layer skips a full
/// layer's pairs, global stops at the first refusal) and read slot 0 back. `None`: the tier is off or no
/// slot fits.
pub(in crate::qwen_forward) fn open_tier<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    moe: &MoeWeightCache<'ctx>,
    (config, prefill_capacity, request): (&ExpertTierConfig, usize, full_residency::Request),
    memory: &MemoryServices,
) -> Result<Option<(OriginalExpertCache<'ctx>, usize)>> {
    config.validate()?;
    if !config.enabled() {
        return Ok(None);
    }
    let bank = moe.original_expert_bank().ok_or(Error::IdentityMismatch)?;
    let (profile, mut pacer) = ranked_experts(binding, context, config, request)?;
    warn_decode_headroom(config);
    let mut options = cache_options(config, profile.is_some(), prefill_capacity)?;
    options.tail_bytes = if pacer.is_some() { request.prompt_tail_bytes } else { 0 };
    // The MTP head is bound before the cache in this stack: nothing pending to reserve for it.
    let Some(mut cache) = original_cache_startup::open(binding, context, options, profile.as_ref(), 0)? else {
        return Ok(None);
    };
    let filled = fill_and_pin(binding, moe, (&bank, &mut cache), (config, profile.as_ref(), pacer.as_mut()), memory)?;
    if let Some(pacer) = &pacer {
        full_residency::note_warmed(filled, pacer);
    }
    Ok(Some((cache, filled)))
}
/// The experts the cache is filled with, in rank order: the operator's profile file, else the computed placement of
/// the profile's policy (`full_residency`) with the pacer that reads it from the mapped file; none: the hot subset.
fn ranked_experts(
    binding: &ModelBinding,
    context: &Context<'_>,
    config: &ExpertTierConfig,
    request: full_residency::Request,
) -> Result<(Option<OriginalRankedExperts>, Option<full_residency::Pacer>)> {
    if let Some(profile) = read_profile(config, binding)? {
        return Ok((Some(profile), None));
    }
    Ok(match full_residency::choose(binding, context, config, request)? {
        Some(resident) => (Some(resident.ranked), Some(resident.pacer)),
        None => (None, None),
    })
}
/// Fills the opened cache from a non-empty profile and pins the complement within the resident budget.
fn fill_and_pin<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    (bank, cache): (&Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>, &mut OriginalExpertCache<'ctx>),
    (config, profile, pacer): (&ExpertTierConfig, Option<&OriginalRankedExperts>, Option<&mut full_residency::Pacer>),
    memory: &MemoryServices,
) -> Result<usize> {
    let ranked = profile.filter(|p| !p.is_empty());
    let filled = match ranked {
        Some(profile) => fill_from_profile(binding, moe, bank, cache, (profile, pacer))?,
        None => 0,
    };
    if config.resident_budget_gib > 0.0 && bank.pageable() {
        // A computed placement ranks only the experts it keeps in VRAM, so its list alone has no complement to pin.
        let every = OriginalRankedExperts::all(binding.routed_shape());
        let order = pin_order(ranked.map_or(&[], OriginalRankedExperts::pairs), every.pairs());
        pin_resident_complement(memory, bank, cache, &order, config.resident_budget_gib)?;
    }
    Ok(filled)
}
/// The order the resident budget covers experts in: `ranked` (hottest first), then every other expert of `all`,
/// each expert once.
fn pin_order(ranked: &[(u16, u16)], all: &[(u16, u16)]) -> Vec<(u16, u16)> {
    let mut seen = std::collections::HashSet::with_capacity(all.len());
    ranked.iter().chain(all).copied().filter(|&pair| seen.insert(pair)).collect()
}
fn read_profile(config: &ExpertTierConfig, binding: &ModelBinding) -> Result<Option<OriginalRankedExperts>> {
    match &config.profile {
        Some(path) => Ok(Some(OriginalRankedExperts::read(path, binding)?)),
        None => Ok(None),
    }
}
fn warn_decode_headroom(config: &ExpertTierConfig) {
    if config.slots < 0 && config.decode_headroom_mib() < VANILLA_FREE_FLOOR_MIB as isize {
        eprintln!(
            "leleka-serve: WARNING: the VRAM reserves ({} + {} MiB) leave {} MiB free at decode after the {} MiB \
             verifier assembly, below the {} MiB vanilla Strata runs with; the first request may not fit",
            config.reserve_mib,
            config.decode_reserve_mib,
            config.decode_headroom_mib(),
            VERIFIER_ASSEMBLY_MIB,
            VANILLA_FREE_FLOOR_MIB
        );
    }
}
fn cache_options(
    config: &ExpertTierConfig,
    has_profile: bool,
    prefill_capacity: usize,
) -> Result<OriginalCacheOptions> {
    Ok(OriginalCacheOptions {
        slots: config.effective_slots(),
        reserve_mib: config.reserve_mib.checked_add(config.decode_reserve_mib).ok_or(Error::Overflow)?,
        prefill_capacity,
        prefill_borrow: config.prefill_borrow && has_profile,
        per_layer: config.per_layer,
        tail_bytes: 0,
    })
}
/// Fills the opened cache from the profile (ranked order, blocking) and reads slot 0 back; returns the slots filled.
fn fill_from_profile<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    bank: &Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>,
    cache: &mut OriginalExpertCache<'ctx>,
    (profile, pacer): (&OriginalRankedExperts, Option<&mut full_residency::Pacer>),
) -> Result<usize> {
    let filled = fill_ranked(binding, moe, bank, cache, (profile, pacer))?;
    if filled > 0 {
        let (layer, expert) = profile.pairs()[0];
        let slot = usize::try_from(cache.slot_of(usize::from(layer), usize::from(expert)))
            .map_err(|_| Error::IdentityMismatch)?;
        let spans = moe.original_expert_spans(binding, u32::from(layer), u32::from(expert))?;
        cache.verify_slot(slot, bank, &spans).map_err(|e| driver_error(&e))?;
    }
    Ok(filled)
}
fn fill_ranked<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    bank: &Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>,
    cache: &mut OriginalExpertCache<'ctx>,
    (profile, mut pacer): (&OriginalRankedExperts, Option<&mut full_residency::Pacer>),
) -> Result<usize> {
    let mut filled = 0usize;
    let per_layer = cache.per_layer_admission();
    let want = if per_layer { profile.pairs().len() } else { profile.pairs().len().min(cache.slots()) };
    for &(layer, expert) in &profile.pairs()[..want] {
        let slot = cache.admit(usize::from(layer), usize::from(expert)).map_err(|e| driver_error(&e))?;
        if slot < 0 {
            if per_layer {
                continue;
            }
            break;
        }
        let spans = moe.original_expert_spans(binding, u32::from(layer), u32::from(expert))?;
        cache.fill_slot_blocking(slot as usize, Rc::clone(bank), spans).map_err(|e| driver_error(&e))?;
        filled += 1;
        if let Some(pacer) = pacer.as_deref_mut() {
            pacer.paced(usize::from(layer));
        }
    }
    Ok(filled)
}

const GIB: f64 = 1_073_741_824.0;

/// generate.cpp `--resident-budget-gib N` over the low-RAM (file-mapped) bank: the experts the VRAM cache does
/// not hold, in the order of `experts`, page-locked in RAM while they fit N GiB, clamped like
/// `FileExpertSource::pin_cache_complement` to `MemAvailable` less the 4 GiB headroom and a 0.25 GiB margin.
fn pin_resident_complement(
    memory: &MemoryServices,
    bank: &leleka_cuda_driver::MappedExpertBank<'_>,
    cache: &OriginalExpertCache<'_>,
    experts: &[(u16, u16)],
    budget_gib: f64,
) -> Result<()> {
    let available = mem_available_bytes();
    // the governor's soft floor + reserve (4 GiB headroom and a 0.25 GiB margin without one)
    let room = crate::memory_governor::complement_room(memory, available);
    let budget = ((budget_gib * GIB) as u64).min(room);
    let ranked = ranked_complement(cache, experts);
    let started = leleka_obs::time::Clock::now(&leleka_obs::time::SystemClock);
    match bank.pin_resident(&ranked, budget) {
        Ok((held, bytes)) => eprintln!(
            "leleka-serve: resident RAM budget {:.2} GiB (asked {budget_gib:.2}, {:.2} GiB available): \
             {held} experts the VRAM cache does not hold page-locked by rank ({:.2} GiB) in {:.1} s; \
             the rest read from the file",
            budget as f64 / GIB,
            available as f64 / GIB,
            bytes as f64 / GIB,
            started.elapsed().as_secs_f64()
        ),
        // #403: a budget that cannot be kept is a warning; every miss is read from the file pages instead
        Err(e) => eprintln!(
            "leleka-serve: WARNING: the resident RAM budget cannot be kept ({e:?}); experts are read from the file"
        ),
    }
    Ok(())
}
/// The experts of the ranked list the VRAM cache does not hold, in the list's order.
fn ranked_complement(cache: &OriginalExpertCache<'_>, experts: &[(u16, u16)]) -> Vec<(u8, u32)> {
    experts
        .iter()
        .filter(|&&(layer, expert)| cache.slot_of(usize::from(layer), usize::from(expert)) < 0)
        .map(|&(layer, expert)| (layer as u8, u32::from(expert)))
        .collect()
}
/// `MemAvailable` in bytes (0 when the meminfo text is unreadable).
fn mem_available_bytes() -> u64 {
    #[cfg(not(target_os = "windows"))]
    let meminfo = std::fs::read_to_string("/proc/meminfo");
    // Windows: the same text, rendered from GlobalMemoryStatusEx by leleka-memory.
    #[cfg(target_os = "windows")]
    let meminfo = {
        use leleka_memory::ProcSource;
        leleka_memory_os::HostProc::default().read("/proc/meminfo")
    };
    meminfo
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_ascii_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map_or(0, |kib| kib * 1024)
}

/// The serve stack's loan test (generate.cpp `fits_one`, fixed chunk): the prompt path's buffers for the
/// configured chunk come from the cache's last `k` slots when `0 < k` and `k + 128 <= slots`. Unlike the
/// Original the chunk is not halved to fit: the prompt executor is built for exactly this capacity.
pub(in crate::qwen_forward) fn loan_slots(
    cache: &OriginalExpertCache<'_>,
    bytes_needed: usize,
) -> Result<Option<usize>> {
    let k = cache.lend_slots(bytes_needed).map_err(|e| driver_error(&e))?;
    Ok((k > 0 && k.checked_add(LOAN_FLOOR).is_some_and(|n| n <= cache.slots())).then_some(k))
}

/// generate.cpp `refill`: every lent slot gets its own expert's bytes back from the bank (queued, one wait),
/// so the windows always see the whole cache. Returns the slots refilled.
pub(in crate::qwen_forward) fn refill_lent<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    cache: &mut OriginalExpertCache<'ctx>,
    known: &mut SpanCache,
    defer_wait: bool,
) -> Result<usize> {
    let bank = moe.original_expert_bank().ok_or(Error::IdentityMismatch)?;
    let refilled = if binding.settings().memory.refill_batch {
        refill_lent_batched(binding, moe, cache, known, (&bank, defer_wait))?
    } else {
        refill_lent_per_copy(binding, moe, cache, known, (&bank, defer_wait))?
    };
    if defer_wait {
        // the copies run behind the host's assembly of the decode phase; `settle_refill` waits for them before any
        // window reads the cache
        return Ok(refilled);
    }
    settle_refill(cache)?;
    Ok(refilled)
}
/// One `fill_slot_queued` (three or more `cuMemcpyHtoDAsync_v2`) per lent slot.
fn refill_lent_per_copy<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    cache: &mut OriginalExpertCache<'ctx>,
    known: &mut SpanCache,
    (bank, defer_wait): (&Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>, bool),
) -> Result<usize> {
    let cached = binding.settings().memory.span_cache;
    let mut refilled = 0usize;
    for slot in 0..cache.slots() {
        let Some((layer, expert)) = cache.needs_refill(slot).map_err(|e| driver_error(&e))? else { continue };
        let span_spans = super::super::original_serve_profile::span("refill.spans");
        let spans = lent_spans(binding, moe, (known, cached), (layer, expert))?;
        drop(span_spans);
        let _span_queue = super::super::original_serve_profile::span("refill.queue");
        queue_lent(cache, (slot, bank, spans), defer_wait)?;
        refilled += 1;
    }
    Ok(refilled)
}
/// `LELEKA_REFILL_BATCH`: the same slots, spans and pieces in the same order, queued by one
/// `fill_slots_queued_batched` (`cuMemcpyBatchAsync_v2` calls of `REFILL_BATCH_COPIES` copies).
fn refill_lent_batched<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    cache: &mut OriginalExpertCache<'ctx>,
    known: &mut SpanCache,
    (bank, defer_wait): (&Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>, bool),
) -> Result<usize> {
    let cached = binding.settings().memory.span_cache;
    let mut fills = Vec::new();
    for slot in 0..cache.slots() {
        let Some((layer, expert)) = cache.needs_refill(slot).map_err(|e| driver_error(&e))? else { continue };
        let _span_spans = super::super::original_serve_profile::span("refill.spans");
        fills.push((slot, lent_spans(binding, moe, (known, cached), (layer, expert))?));
    }
    if fills.is_empty() {
        return Ok(0);
    }
    let _span_queue = super::super::original_serve_profile::span("refill.queue");
    let options = RefillBatchOptions { own_stream: defer_wait, max_copies_per_call: REFILL_BATCH_COPIES };
    let report = cache.fill_slots_queued_batched(bank, fills, options).map_err(|e| driver_error(&e))?;
    Ok(report.slots)
}
/// The bank spans of a lent slot's own expert, from the span cache when it is on.
fn lent_spans(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'_>,
    (known, cached): (&mut SpanCache, bool),
    (layer, expert): (usize, usize),
) -> Result<[ResidentExpertBankSpan; 3]> {
    if let Some(spans) = if cached { known.get(layer, expert as u32) } else { None } {
        return Ok(spans);
    }
    let spans = moe.original_expert_spans(binding, layer as u32, expert as u32)?;
    if cached {
        known.insert(layer, expert as u32, spans.clone());
    }
    Ok(spans)
}
fn queue_lent<'ctx>(
    cache: &mut OriginalExpertCache<'ctx>,
    (slot, bank, spans): (usize, &Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>, [ResidentExpertBankSpan; 3]),
    defer_wait: bool,
) -> Result<()> {
    if defer_wait {
        cache.fill_slot_queued_async(slot, Rc::clone(bank), spans).map_err(|e| driver_error(&e))
    } else {
        cache.fill_slot_queued(slot, Rc::clone(bank), spans).map_err(|e| driver_error(&e))
    }
}

/// Wait for the refill copies queued by `refill_lent(.., defer_wait = true)` (a no-op when none are queued).
pub(in crate::qwen_forward) fn settle_refill(cache: &mut OriginalExpertCache<'_>) -> Result<()> {
    let _span_sync = super::super::original_serve_profile::span("refill.sync");
    cache.sync_queued().map_err(|e| driver_error(&e))
}

/// Copies per `cuMemcpyBatchAsync_v2` call of the batched refill (about 170 slots of three pieces).
const REFILL_BATCH_COPIES: usize = 512;

#[cfg(test)]
mod tests {
    use super::pin_order;

    #[test]
    fn the_budget_covers_the_ranked_experts_first_and_then_every_other_one_once() {
        let all = [(0, 0), (0, 1), (1, 0), (1, 1)];
        assert_eq!(pin_order(&[(1, 1), (0, 1), (1, 1)], &all), [(1, 1), (0, 1), (0, 0), (1, 0)]);
        assert_eq!(pin_order(&[], &all), all);
    }
}
