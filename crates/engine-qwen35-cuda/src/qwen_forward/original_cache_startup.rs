//! Literal generate.cpp expert-cache sizing/retry and STRP profile reader.
//! Counts are planning metadata; only the returned physical cache owns slots.
use super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{ModelBinding, MoeMatrixRole};
use leleka_cuda_driver::{Context, OriginalExpertCache};
use std::{fs::File, io::Read, path::Path};

pub(crate) struct OriginalRankedExperts {
    pairs: Vec<(u16, u16)>,
    requested_slots: u32,
}
impl OriginalRankedExperts {
    /// Original ignores the version and trailing bytes, and preserves order
    /// and duplicate pairs. A different topology is refused before any fill.
    pub(crate) fn read(path: &Path, binding: &ModelBinding) -> Result<Self> {
        let mut file = File::open(path).map_err(|_| Error::InputRead)?;
        let mut header = [0u8; 24];
        file.read_exact(&mut header).map_err(|_| Error::InputRead)?;
        if &header[..4] != b"STRP" {
            return Err(Error::IdentityMismatch);
        }
        let word = |at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        let (layers, experts, want, count) = (word(8), word(12), word(16), word(20));
        if layers != binding.layer_count() || experts != 512 || count > want {
            return Err(Error::InvalidDimension);
        }
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(count as usize).map_err(|_| Error::InputAllocation)?;
        for _ in 0..count {
            let mut raw = [0u8; 4];
            file.read_exact(&mut raw).map_err(|_| Error::InputRead)?;
            let pair = (u16::from_le_bytes([raw[0], raw[1]]), u16::from_le_bytes([raw[2], raw[3]]));
            if u32::from(pair.0) >= layers || u32::from(pair.1) >= experts {
                return Err(Error::InvalidDimension);
            }
            pairs.push(pair);
        }
        Ok(Self { pairs, requested_slots: want })
    }
    pub(crate) fn pairs(&self) -> &[(u16, u16)] {
        &self.pairs
    }
    pub(crate) fn requested_slots(&self) -> u32 {
        self.requested_slots
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct OriginalCacheOptions {
    /// -1=auto, 0=off, positive=explicit slots, as in Original.
    pub slots: i32,
    pub reserve_mib: usize,
    pub prefill_capacity: usize,
    pub prefill_borrow: bool,
    pub per_layer: bool,
}
struct Geometry {
    layer_bytes: [usize; 48],
    max_blob: usize,
}
impl Geometry {
    fn from_binding(binding: &ModelBinding) -> Result<Self> {
        if binding.layer_count() != 48 {
            return Err(Error::InvalidDimension);
        }
        let mut layer_bytes = [0usize; 48];
        for (layer, total) in layer_bytes.iter_mut().enumerate() {
            for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
                let d = binding.moe_preload_descriptor(layer as u32, 0, role).map_err(|_| Error::IdentityMismatch)?;
                if d.layer != layer as u32 || d.expert != Some(0) {
                    return Err(Error::IdentityMismatch);
                }
                *total = total.checked_add(d.bytes).ok_or(Error::Overflow)?;
            }
        }
        let max_blob = *layer_bytes.iter().max().ok_or(Error::InvalidDimension)?;
        if max_blob == 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(Self { layer_bytes, max_blob })
    }
}
/// `layers`: the per-layer plan (`--expert-cache-per-layer` on a native pack, generate.cpp ~6333): `quota` slots of EACH layer's own blob
/// size, in layer order (layer l owns slots l * quota .. (l + 1) * quota, the table's ranges), instead of `slots` slots of the largest blob.
/// Per-arm override of `LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED` for paired passes in one process (-1: none, 0: uniform slots, 1: each layer's own blob size).
static SIZED_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub(crate) fn set_sized_override(value: i8) {
    SIZED_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
fn sized_per_layer() -> bool {
    match SIZED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => crate::settings::process().memory.per_layer_sized,
    }
}
struct Plan {
    slots: usize,
    sizes: Vec<usize>,
    blob: usize,
    layers: Option<(usize, [usize; 48])>,
}
impl Plan {
    fn bytes(&self) -> Result<usize> {
        if self.sizes.is_empty() {
            self.slots.checked_mul(self.blob).ok_or(Error::Overflow)
        } else {
            self.sizes.iter().try_fold(0usize, |n, &s| n.checked_add(align(s)?).ok_or(Error::Overflow))
        }
    }
    /// The per-layer list for `quota` slots per layer.
    fn per_layer_sizes(quota: usize, layer_bytes: &[usize; 48]) -> Result<Vec<usize>> {
        let mut sizes = Vec::new();
        sizes.try_reserve_exact(quota.checked_mul(48).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
        for &b in layer_bytes {
            for _ in 0..quota {
                sizes.push(b);
            }
        }
        Ok(sizes)
    }
    fn shrink_to(&mut self, keep: usize) -> Result<bool> {
        if keep == 0 {
            self.slots = 0;
            self.sizes.clear();
            return Ok(false);
        }
        if let Some((quota, layer_bytes)) = &mut self.layers {
            // the same quota of every layer that fits `keep` (a truncated list would shift the layers' slot ranges)
            let sum = layer_bytes.iter().try_fold(0usize, |n, &b| n.checked_add(align(b)?).ok_or(Error::Overflow))?;
            *quota = (keep / sum).min(512);
            if *quota == 0 {
                self.slots = 0;
                self.sizes.clear();
                return Ok(false);
            }
            self.sizes = Self::per_layer_sizes(*quota, layer_bytes)?;
            self.slots = self.sizes.len();
            return Ok(true);
        }
        if self.sizes.is_empty() {
            self.slots = keep / self.blob;
        } else {
            let (mut used, mut count) = (0usize, 0usize);
            while count < self.sizes.len() {
                let next = used.checked_add(align(self.sizes[count])?).ok_or(Error::Overflow)?;
                if next > keep {
                    break;
                }
                used = next;
                count += 1;
            }
            self.sizes.truncate(count);
            self.slots = count;
        }
        Ok(self.slots > 0)
    }
}
fn align(bytes: usize) -> Result<usize> {
    Ok(bytes.checked_add(255).ok_or(Error::Overflow)? & !255)
}
fn driver(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}

/// Bytes the cache may be sized against: the card's free VRAM, but never more than the Context budget still allows. The Context charges
/// every allocation (`allocated_bytes`) against `budget_bytes` and refuses past it with `BudgetExceeded`; the owners that allocate after
/// the cache (the QSA/prefill buffers of the first chunk, the per-request verifier) need the reserve under the BUDGET as well as on the card.
/// Sized from the card alone, a build that saved physical memory without saving accounted bytes (the dense slabs: the driver's rounding is
/// not charged) grew the cache to 305 MiB under a 30 GiB budget and the first 8192-token chunk died in layer 27 with `BudgetExceeded`.
pub(crate) fn usable_room(card_free: usize, budget: usize, allocated: usize) -> usize {
    card_free.min(budget.saturating_sub(allocated))
}

/// Real card readings and original sized-prefix / 3/4 retry policy. The caller
/// supplies the actual not-yet-bound MTP head charge, never a guessed reserve.
pub(crate) fn open<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    options: OriginalCacheOptions,
    profile: Option<&OriginalRankedExperts>,
    pending_mtp_bind_bytes: usize,
) -> Result<Option<OriginalExpertCache<'ctx>>> {
    if options.slots < -1 {
        return Err(Error::InvalidDimension);
    }
    if options.slots == 0 {
        return Ok(None);
    }
    let geometry = Geometry::from_binding(binding)?;
    let auto = options.slots < 0;
    let reserve = options.reserve_mib.checked_mul(1 << 20).ok_or(Error::Overflow)?;
    let free = usable_room(context.memory_info().map_err(driver)?.0, context.budget_bytes(), context.allocated_bytes());
    let mut slots = if auto {
        let prefill_mib = if options.prefill_capacity > 0 && !options.prefill_borrow {
            160usize
                .checked_add(options.prefill_capacity.checked_mul(680).ok_or(Error::Overflow)? / 1024)
                .ok_or(Error::Overflow)?
        } else {
            0
        };
        let reserved = reserve
            .checked_add(prefill_mib.checked_mul(1 << 20).ok_or(Error::Overflow)?)
            .and_then(|n| n.checked_add(pending_mtp_bind_bytes))
            .ok_or(Error::Overflow)?;
        free.saturating_sub(reserved) / geometry.max_blob
    } else {
        options.slots as usize
    };
    if auto {
        if let Some(profile) = profile.filter(|p| !p.is_empty()) {
            slots = slots.min(profile.pairs.len());
        }
    }
    let mut plan = Plan { slots, sizes: Vec::new(), blob: geometry.max_blob, layers: None };
    // Row "5090 gap to vanilla": the per-layer cache took `slots` slots of the LARGEST layer blob (2.54 MiB; 8,702 slots in 21.6 GiB) where the Original
    // (and vanilla Strata) give each layer slots of its own blob size (about 1.94 MiB on average; 12,575 slots in 23.9 GiB with the profile). Same VRAM,
    // 30 % more resident experts. LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED=0 keeps the uniform slots (the A/B arm).
    if options.per_layer && slots > 0 && sized_per_layer() {
        let free =
            usable_room(context.memory_info().map_err(driver)?.0, context.budget_bytes(), context.allocated_bytes());
        let cap = slots.checked_mul(geometry.max_blob).ok_or(Error::Overflow)?.min(free.saturating_sub(reserve));
        let sum =
            geometry.layer_bytes.iter().try_fold(0usize, |n, &b| n.checked_add(align(b)?).ok_or(Error::Overflow))?;
        let quota = (cap / sum).min(512);
        if quota > 0 {
            plan.sizes = Plan::per_layer_sizes(quota, &geometry.layer_bytes)?;
            plan.slots = plan.sizes.len();
            plan.layers = Some((quota, geometry.layer_bytes));
        }
    }
    if let Some(profile) = profile.filter(|p| !p.is_empty() && !options.per_layer && slots > 0) {
        // Original rereads the card before sizing variable slots.
        let free =
            usable_room(context.memory_info().map_err(driver)?.0, context.budget_bytes(), context.allocated_bytes());
        let cap = slots.checked_mul(geometry.max_blob).ok_or(Error::Overflow)?.min(free.saturating_sub(reserve));
        plan.sizes.try_reserve_exact(profile.pairs.len()).map_err(|_| Error::InputAllocation)?;
        let mut used = 0usize;
        for &(layer, _) in &profile.pairs {
            let bytes = geometry.layer_bytes[usize::from(layer)];
            let next = used.checked_add(align(bytes)?).ok_or(Error::Overflow)?;
            if next > cap {
                break;
            }
            used = next;
            plan.sizes.push(bytes);
        }
        plan.slots = plan.sizes.len();
    }
    if plan.slots == 0 {
        return Ok(None);
    }
    let (mut failed, mut zero_reads) = (0usize, 0usize);
    // Same optional fault-injection knob; no execution is done by this source port.
    let mut fake_fails = crate::settings::process().memory.test_cache_fail;
    for attempt in 0usize.. {
        let opened = if fake_fails > 0 {
            fake_fails -= 1;
            Err(leleka_cuda_driver::Error::BudgetExceeded)
        } else if plan.sizes.is_empty() {
            context.original_expert_cache_uniform(plan.slots, 48, 512, geometry.max_blob)
        } else {
            context.original_expert_cache_sized(&plan.sizes, 48, 512)
        };
        let mut cache = match opened {
            Ok(cache) => cache,
            Err(primary) => {
                if auto && failed < 8 && plan.shrink_to(plan.bytes()? / 4 * 3)? {
                    failed += 1;
                    continue;
                }
                return Err(driver(primary));
            }
        };
        if !auto || attempt - failed >= 6 {
            cache.set_per_layer_admission(options.per_layer);
            return Ok(Some(cache));
        }
        // the card's free bytes, and what the Context budget still lets the lazily allocated owners take
        let free = usable_room(
            cache.zero_written_free_info().map_err(driver)?,
            context.budget_bytes(),
            context.allocated_bytes(),
        );
        if free >= reserve.saturating_sub(64 << 20) {
            cache.set_per_layer_admission(options.per_layer);
            return Ok(Some(cache));
        }
        let mut give = reserve.saturating_sub(free).checked_add(64 << 20).ok_or(Error::Overflow)?;
        if free < 16 << 20 {
            zero_reads += 1;
            give = give.max(if zero_reads <= 2 { 1 << 30 } else { cache.bytes() / 4 });
        }
        let keep = cache.bytes().saturating_sub(give);
        cache.close().map_err(driver)?;
        if !plan.shrink_to(keep)? {
            return Ok(None);
        }
    }
    unreachable!()
}

#[cfg(test)]
mod budget_room_tests {
    use super::*;
    const MIB: usize = 1 << 20;

    #[test]
    fn the_cache_is_sized_against_the_smaller_of_the_card_and_the_context_budget() {
        assert_eq!(usable_room(23_000 * MIB, 30_720 * MIB, 7_000 * MIB), 23_000 * MIB, "the card binds");
        assert_eq!(usable_room(23_633 * MIB, 30_720 * MIB, 7_650 * MIB), 23_070 * MIB, "the budget binds");
        assert_eq!(
            usable_room(23_633 * MIB, 30_720 * MIB, 31_000 * MIB),
            0,
            "an exhausted budget leaves nothing, never wraps"
        );
    }

    /// The failed 5090 run (slots-noseed-r2): 23,633 MiB free on the card, 7,650 MiB already charged, a 30 GiB budget, reserves 700 + 130.
    /// Sized from the card the cache took 22,765 MiB and left 305 MiB of budget for the first chunk's lazy buffers; sized from the room
    /// it leaves the whole reserve under the budget.
    #[test]
    fn the_reserve_stays_under_the_budget_as_well_as_on_the_card() {
        let (free, budget, charged, reserve) = (23_633 * MIB, 30_720 * MIB, 7_650 * MIB, 830 * MIB);
        let cap = usable_room(free, budget, charged).saturating_sub(reserve);
        assert!(budget - charged - cap >= reserve);
        assert!(free - cap >= reserve);
        let old_cap = free.saturating_sub(reserve);
        assert!(
            budget - charged - old_cap < 400 * MIB,
            "the card-only sizing left {} MiB",
            (budget - charged - old_cap) / MIB
        );
    }
}

#[cfg(test)]
mod per_layer_plan_tests {
    use super::*;
    fn layer_bytes() -> [usize; 48] {
        let mut b = [2_000_000usize; 48];
        b[3] = 2_660_000;
        b[47] = 1_500_000;
        b
    }
    #[test]
    fn the_per_layer_list_is_a_quota_of_every_layers_own_blob_in_layer_order() {
        let lb = layer_bytes();
        let sizes = Plan::per_layer_sizes(5, &lb).unwrap();
        assert_eq!(sizes.len(), 5 * 48);
        for layer in 0..48 {
            assert!(
                sizes[layer * 5..(layer + 1) * 5].iter().all(|&s| s == lb[layer]),
                "layer {layer} owns slots layer * quota .."
            );
        }
    }
    #[test]
    fn a_shrunk_per_layer_plan_keeps_the_layer_ranges_and_fits_the_bytes() {
        let lb = layer_bytes();
        let quota = 100;
        let sizes = Plan::per_layer_sizes(quota, &lb).unwrap();
        let mut plan = Plan { slots: sizes.len(), sizes, blob: 2_660_000, layers: Some((quota, lb)) };
        let before = plan.bytes().unwrap();
        assert!(plan.shrink_to(before / 4 * 3).unwrap());
        let q = plan.slots / 48;
        assert_eq!(plan.slots, q * 48);
        assert!(q < quota && q > 0);
        assert!(plan.bytes().unwrap() <= before / 4 * 3);
        for layer in 0..48 {
            assert!(plan.sizes[layer * q..(layer + 1) * q].iter().all(|&s| s == lb[layer]));
        }
        assert!(!plan.shrink_to(0).unwrap());
    }
    #[test]
    fn the_sized_per_layer_cache_holds_more_experts_than_slots_of_the_largest_blob_in_the_same_bytes() {
        let lb = layer_bytes();
        let bytes = 21 << 30;
        let uniform = bytes / 2_660_000;
        let sum: usize = lb.iter().map(|&b| align(b).unwrap()).sum();
        assert!((bytes / sum) * 48 > uniform);
    }
}
