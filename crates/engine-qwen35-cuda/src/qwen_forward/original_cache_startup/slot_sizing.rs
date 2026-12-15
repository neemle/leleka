//! How `original_cache_startup::open` decides the number and size of the expert cache slots, and the open-and-squeeze
//! retry that shrinks the plan after a refusal. Separate from `open` so the sizing rules read on their own.

use super::{
    Context, Error, Geometry, OriginalCacheOptions, OriginalExpertCache, OriginalRankedExperts, Plan, Result, align,
    driver, sized_per_layer, usable_room,
};
use crate::model_binding::weight_binding::RoutedShape;

/// The room the cache may be sized against right now: the card's free bytes under the Context budget.
fn room(context: &Context<'_>) -> Result<usize> {
    Ok(usable_room(context.memory_info().map_err(driver)?.0, context.budget_bytes(), context.allocated_bytes()))
}

/// The batch buffers the prompt path will allocate itself when it cannot borrow the cache's slots.
fn prefill_reserve_mib(options: &OriginalCacheOptions) -> Result<usize> {
    if options.prefill_capacity > 0 && !options.prefill_borrow {
        160usize
            .checked_add(options.prefill_capacity.checked_mul(680).ok_or(Error::Overflow)? / 1024)
            .ok_or(Error::Overflow)
    } else {
        Ok(0)
    }
}

/// Explicit slots, or (auto) the room left after the reserves in whole blobs, never more than the profile ranks.
pub(super) fn initial_slots(
    options: &OriginalCacheOptions,
    geometry: &Geometry,
    sizing: (usize, usize, usize),
    profile: Option<&OriginalRankedExperts>,
) -> Result<usize> {
    let (free, reserve, pending_mtp_bind_bytes) = sizing;
    if options.slots >= 0 {
        return Ok(options.slots as usize);
    }
    let prefill_mib = prefill_reserve_mib(options)?;
    let reserved = reserve
        .checked_add(prefill_mib.checked_mul(1 << 20).ok_or(Error::Overflow)?)
        .and_then(|n| n.checked_add(pending_mtp_bind_bytes))
        .ok_or(Error::Overflow)?;
    let slots = free.saturating_sub(reserved) / geometry.max_blob;
    Ok(profile.filter(|p| !p.is_empty()).map_or(slots, |profile| slots.min(profile.pairs().len())))
}

/// Row "5090 gap to vanilla": the per-layer cache took `slots` slots of the LARGEST layer blob (2.54 MiB; 8,702 slots
/// in
/// 21.6 GiB) where the Original (and vanilla Strata) give each layer slots of its own blob size (about 1.94 MiB on
/// average; 12,575 slots in 23.9 GiB with the profile). Same VRAM, 30 % more resident experts.
/// LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED=0 keeps the uniform slots (the A/B arm).
fn size_per_layer(
    context: &Context<'_>,
    geometry: &Geometry,
    slots: usize,
    reserve: usize,
    plan: &mut Plan,
) -> Result<()> {
    let free = room(context)?;
    let cap = slots.checked_mul(geometry.max_blob).ok_or(Error::Overflow)?.min(free.saturating_sub(reserve));
    let sum = geometry.layer_bytes.iter().try_fold(0usize, |n, &b| n.checked_add(align(b)?).ok_or(Error::Overflow))?;
    let quota = (cap / sum).min(geometry.shape.experts);
    if quota > 0 {
        plan.sizes = Plan::per_layer_sizes(quota, &geometry.layer_bytes)?;
        plan.slots = plan.sizes.len();
        plan.layers = Some((quota, geometry.layer_bytes.clone()));
    }
    Ok(())
}

/// The profile's slots, each of its layer's own blob size, as many as fit. Original rereads the card before sizing.
fn size_by_profile(
    context: &Context<'_>,
    profile: &OriginalRankedExperts,
    state: (&Geometry, usize, usize),
    plan: &mut Plan,
) -> Result<()> {
    let (geometry, slots, reserve) = state;
    let free = room(context)?;
    let cap = slots.checked_mul(geometry.max_blob).ok_or(Error::Overflow)?.min(free.saturating_sub(reserve));
    plan.sizes.try_reserve_exact(profile.pairs().len()).map_err(|_| Error::InputAllocation)?;
    let mut used = 0usize;
    for &(layer, _) in profile.pairs() {
        let bytes = geometry.layer_bytes[usize::from(layer)];
        let next = used.checked_add(align(bytes)?).ok_or(Error::Overflow)?;
        if next > cap {
            break;
        }
        used = next;
        plan.sizes.push(bytes);
    }
    plan.slots = plan.sizes.len();
    Ok(())
}

/// The plan of the slots: uniform, per layer, or by the profile.
pub(super) fn size_plan(
    context: &Context<'_>,
    (options, profile): (&OriginalCacheOptions, Option<&OriginalRankedExperts>),
    state: (Geometry, usize, usize),
    per_layer_sized: bool,
) -> Result<Plan> {
    let (geometry, slots, reserve) = state;
    let mut plan = Plan { slots, sizes: Vec::new(), blob: geometry.max_blob, shape: geometry.shape, layers: None };
    if options.per_layer && slots > 0 && sized_per_layer(per_layer_sized) {
        size_per_layer(context, &geometry, slots, reserve, &mut plan)?;
    }
    if let Some(profile) = profile.filter(|p| !p.is_empty() && !options.per_layer && slots > 0) {
        size_by_profile(context, profile, (&geometry, slots, reserve), &mut plan)?;
        append_tail(context, (&geometry, options.tail_bytes, reserve), &mut plan)?;
    }
    Ok(plan)
}

/// The empty slots after the profile's slots that the prompt path borrows (`tail_bytes`), as many as the room left
/// after the reserve holds: a loan then takes no resident expert's slot.
fn append_tail(
    context: &Context<'_>,
    (geometry, tail_bytes, reserve): (&Geometry, usize, usize),
    plan: &mut Plan,
) -> Result<()> {
    let wanted = geometry.tail_slots(tail_bytes);
    if wanted == 0 || plan.sizes.is_empty() {
        return Ok(());
    }
    let left = room(context)?.saturating_sub(reserve).saturating_sub(plan.bytes()?);
    for _ in 0..wanted.min(left / align(geometry.max_blob)?) {
        plan.sizes.push(geometry.max_blob);
    }
    plan.slots = plan.sizes.len();
    Ok(())
}

/// The fixed facts of the open-and-squeeze retry.
pub(super) struct Retry {
    pub(super) auto: bool,
    pub(super) per_layer: bool,
    pub(super) reserve: usize,
    pub(super) max_blob: usize,
    /// `LELEKA_TEST_CACHE_FAIL`: how many opens are refused before one may succeed (fault injection).
    pub(super) test_cache_fail: i32,
}

impl Retry {
    pub(super) fn of(
        options: &OriginalCacheOptions,
        (reserve, max_blob): (usize, usize),
        memory: &crate::settings::MemorySettings,
    ) -> Self {
        Self {
            auto: options.slots < 0,
            per_layer: options.per_layer,
            reserve,
            max_blob,
            test_cache_fail: memory.test_cache_fail,
        }
    }
}

/// What a freshly opened cache decided: keep it, or it was closed and the plan shrunk (`None`: nothing fits).
enum Settled<'ctx> {
    Keep(Box<OriginalExpertCache<'ctx>>),
    Retry,
    Nothing,
}

/// Open the cache of the plan; in auto mode shrink it by a quarter after a refusal and squeeze it until the reserve
/// fits.
pub(super) fn open_with_retry<'ctx>(
    context: &'ctx Context<'ctx>,
    retry: &Retry,
    mut plan: Plan,
) -> Result<Option<OriginalExpertCache<'ctx>>> {
    let (mut failed, mut zero_reads) = (0usize, 0usize);
    // Same optional fault-injection knob; no execution is done by this source port.
    let mut fake_fails = retry.test_cache_fail;
    for attempt in 0usize.. {
        let opened = try_open(context, (retry.max_blob, &plan), &mut fake_fails);
        let cache = match opened {
            Ok(cache) => cache,
            Err(primary) if shrink_after_refusal(retry, &mut plan, failed)? => {
                let _ = primary;
                failed += 1;
                continue;
            }
            Err(primary) => return Err(driver(primary)),
        };
        if !retry.auto || attempt - failed >= 6 {
            return Ok(Some(keep(cache, retry)));
        }
        if let Some(done) = squeeze(context, retry, &mut plan, cache, &mut zero_reads)?.finish(retry) {
            return Ok(done);
        }
    }
    unreachable!()
}

/// One attempt at the physical cache of the plan (or the injected refusal).
fn try_open<'ctx>(
    context: &'ctx Context<'ctx>,
    shape: (usize, &Plan),
    fake_fails: &mut i32,
) -> leleka_cuda_driver::Result<OriginalExpertCache<'ctx>> {
    let (max_blob, plan) = shape;
    let RoutedShape { layers, experts, .. } = plan.shape;
    if *fake_fails > 0 {
        *fake_fails -= 1;
        Err(leleka_cuda_driver::Error::BudgetExceeded)
    } else if plan.sizes.is_empty() {
        context.original_expert_cache_uniform(plan.slots, layers, experts, max_blob)
    } else {
        context.original_expert_cache_sized(&plan.sizes, layers, experts)
    }
}

/// In auto mode a refused cache is retried at three quarters of its size, at most eight times.
fn shrink_after_refusal(retry: &Retry, plan: &mut Plan, failed: usize) -> Result<bool> {
    Ok(retry.auto && failed < 8 && plan.shrink_to(plan.bytes()? / 4 * 3)?)
}

impl<'ctx> Settled<'ctx> {
    /// `Some(result)` ends the retry; `None` goes round again with the shrunk plan.
    fn finish(self, retry: &Retry) -> Option<Option<OriginalExpertCache<'ctx>>> {
        match self {
            Settled::Keep(cache) => Some(Some(keep(*cache, retry))),
            Settled::Retry => None,
            Settled::Nothing => Some(None),
        }
    }
}

fn keep<'ctx>(mut cache: OriginalExpertCache<'ctx>, retry: &Retry) -> OriginalExpertCache<'ctx> {
    cache.set_per_layer_admission(retry.per_layer);
    cache
}

/// The card's free bytes, and what the Context budget still lets the lazily allocated owners take: keep the cache when
/// the
/// reserve fits, otherwise give slots back (the whole GiB while the card reads zero) and shrink the plan.
fn squeeze<'ctx>(
    context: &Context<'_>,
    retry: &Retry,
    plan: &mut Plan,
    mut cache: OriginalExpertCache<'ctx>,
    zero_reads: &mut usize,
) -> Result<Settled<'ctx>> {
    let free =
        usable_room(cache.zero_written_free_info().map_err(driver)?, context.budget_bytes(), context.allocated_bytes());
    if free >= retry.reserve.saturating_sub(64 << 20) {
        return Ok(Settled::Keep(Box::new(cache)));
    }
    let mut give = retry.reserve.saturating_sub(free).checked_add(64 << 20).ok_or(Error::Overflow)?;
    if free < 16 << 20 {
        *zero_reads += 1;
        give = give.max(if *zero_reads <= 2 { 1 << 30 } else { cache.bytes() / 4 });
    }
    let keep = cache.bytes().saturating_sub(give);
    cache.close().map_err(driver)?;
    Ok(if plan.shrink_to(keep)? { Settled::Retry } else { Settled::Nothing })
}
