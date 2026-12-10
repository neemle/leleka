//! Literal generate.cpp expert-cache sizing/retry and STRP profile reader.
//! Counts are planning metadata; only the returned physical cache owns slots.
use super::contract::{Error, Result};
use crate::model_binding::weight_binding::{ModelBinding, MoeMatrixRole, RoutedShape};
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
        let (layers, experts, want, count) = read_header(&mut file, binding)?;
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(count as usize).map_err(|_| Error::InputAllocation)?;
        for _ in 0..count {
            pairs.push(read_pair(&mut file, layers, experts)?);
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
    /// Every routed expert of the model, layer by layer in expert order: the rank of a placement that keeps them all
    /// (the order follows the file, so the load reads it forwards).
    pub(crate) fn all(shape: RoutedShape) -> Self {
        Self::first(shape, shape.layers * shape.experts)
    }
    /// The first `resident` experts of the computed placement order (`leleka_model_profile::placement_order`): all of
    /// them layer by layer, else one expert of every layer in turn so each layer keeps an equal share.
    pub(crate) fn first(shape: RoutedShape, resident: usize) -> Self {
        let pairs = leleka_cuda_driver::placement_order(shape.layers, shape.experts, resident);
        let requested_slots = pairs.len() as u32;
        Self { pairs, requested_slots }
    }
}

// (layers, experts, requested slots, pair count) of a STRP header that matches the binding.
fn read_header(file: &mut File, binding: &ModelBinding) -> Result<(u32, u32, u32, u32)> {
    let mut header = [0u8; 24];
    file.read_exact(&mut header).map_err(|_| Error::InputRead)?;
    if &header[..4] != b"STRP" {
        return Err(Error::IdentityMismatch);
    }
    let word = |at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
    let (layers, experts, want, count) = (word(8), word(12), word(16), word(20));
    if layers != binding.layer_count() || experts as usize != binding.routed_shape().experts || count > want {
        return Err(Error::InvalidDimension);
    }
    Ok((layers, experts, want, count))
}
fn read_pair(file: &mut File, layers: u32, experts: u32) -> Result<(u16, u16)> {
    let mut raw = [0u8; 4];
    file.read_exact(&mut raw).map_err(|_| Error::InputRead)?;
    let pair = (u16::from_le_bytes([raw[0], raw[1]]), u16::from_le_bytes([raw[2], raw[3]]));
    if u32::from(pair.0) >= layers || u32::from(pair.1) >= experts {
        return Err(Error::InvalidDimension);
    }
    Ok(pair)
}

#[derive(Clone, Copy)]
pub(crate) struct OriginalCacheOptions {
    /// -1=auto, 0=off, positive=explicit slots, as in Original.
    pub slots: i32,
    pub reserve_mib: usize,
    pub prefill_capacity: usize,
    pub prefill_borrow: bool,
    pub per_layer: bool,
    /// Bytes of empty slots appended after the profile's slots for the prompt path to borrow, so a loan never takes a
    /// resident expert's slot (0: none).
    pub tail_bytes: usize,
}
/// The model's routed layers and the bytes of one routed expert of each (its gate, up and down together).
#[derive(Clone)]
pub(crate) struct Geometry {
    pub(crate) shape: RoutedShape,
    pub(crate) layer_bytes: Vec<usize>,
    pub(crate) max_blob: usize,
}
impl Geometry {
    pub(crate) fn from_binding(binding: &ModelBinding) -> Result<Self> {
        let shape = binding.routed_shape();
        if binding.layer_count() as usize != shape.layers {
            return Err(Error::InvalidDimension);
        }
        let mut layer_bytes = vec![0usize; shape.layers];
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
        Ok(Self { shape, layer_bytes, max_blob })
    }
    /// The bytes of every routed expert of the model, each in a slot of its own layer's size.
    pub(crate) fn experts_bytes(&self) -> Result<usize> {
        let layers = self.layer_bytes.iter().try_fold(0usize, |n, &b| n.checked_add(align(b)?).ok_or(Error::Overflow))?;
        layers.checked_mul(self.shape.experts).ok_or(Error::Overflow)
    }
    /// The aligned slot bytes of one expert of each layer, in layer order.
    pub(crate) fn slot_bytes(&self) -> Result<Vec<u64>> {
        self.layer_bytes.iter().map(|&bytes| align(bytes).map(|aligned| aligned as u64)).collect()
    }
    /// The empty slots (of the largest blob, with one spare for the rounding) that hold `bytes`.
    pub(crate) fn tail_slots(&self, bytes: usize) -> usize {
        if bytes == 0 { 0 } else { bytes.div_ceil(self.max_blob) + 1 }
    }
}
/// `layers`: the per-layer plan (`--expert-cache-per-layer` on a native pack, generate.cpp ~6333): `quota` slots of
/// EACH layer's own blob
/// size, in layer order (layer l owns slots l * quota .. (l + 1) * quota, the table's ranges), instead of `slots` slots
/// of the largest blob.
/// Per-arm override of `LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED` for paired passes in one process (-1: none, 0: uniform
/// slots, 1: each layer's own blob size).
static SIZED_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub(crate) fn set_sized_override(value: i8) {
    SIZED_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
fn sized_per_layer(per_layer_sized: bool) -> bool {
    match SIZED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => per_layer_sized,
    }
}
struct Plan {
    slots: usize,
    sizes: Vec<usize>,
    blob: usize,
    /// The model's layers and experts per layer: the cache's tables.
    shape: RoutedShape,
    layers: Option<(usize, Vec<usize>)>,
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
    fn per_layer_sizes(quota: usize, layer_bytes: &[usize]) -> Result<Vec<usize>> {
        let mut sizes = Vec::new();
        let total = quota.checked_mul(layer_bytes.len()).ok_or(Error::Overflow)?;
        sizes.try_reserve_exact(total).map_err(|_| Error::InputAllocation)?;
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
        if let Some(done) = self.shrink_layers(keep)? {
            return Ok(done);
        }
        if self.sizes.is_empty() {
            self.slots = keep / self.blob;
        } else {
            self.shrink_sizes(keep)?;
        }
        Ok(self.slots > 0)
    }
    /// `None` when the plan has no per-layer quota; otherwise whether any slot is left.
    fn shrink_layers(&mut self, keep: usize) -> Result<Option<bool>> {
        let Some((quota, layer_bytes)) = &mut self.layers else {
            return Ok(None);
        };
        // the same quota of every layer that fits `keep` (a truncated list would shift the layers' slot ranges)
        let sum = layer_bytes.iter().try_fold(0usize, |n, &b| n.checked_add(align(b)?).ok_or(Error::Overflow))?;
        *quota = (keep / sum).min(self.shape.experts);
        if *quota == 0 {
            self.slots = 0;
            self.sizes.clear();
            return Ok(Some(false));
        }
        self.sizes = Self::per_layer_sizes(*quota, layer_bytes)?;
        self.slots = self.sizes.len();
        Ok(Some(true))
    }
    fn shrink_sizes(&mut self, keep: usize) -> Result<()> {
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
        Ok(())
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

/// Bytes the cache may be sized against: the card's free VRAM, but never more than the Context budget still allows. The
/// Context charges
/// every allocation (`allocated_bytes`) against `budget_bytes` and refuses past it with `BudgetExceeded`; the owners
/// that allocate after
/// the cache (the QSA/prefill buffers of the first chunk, the per-request verifier) need the reserve under the BUDGET
/// as well as on the card.
/// Sized from the card alone, a build that saved physical memory without saving accounted bytes (the dense slabs: the
/// driver's rounding is
/// not charged) grew the cache to 305 MiB under a 30 GiB budget and the first 8192-token chunk died in layer 27 with
/// `BudgetExceeded`.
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
    let reserve = options.reserve_mib.checked_mul(1 << 20).ok_or(Error::Overflow)?;
    let free = usable_room(context.memory_info().map_err(driver)?.0, context.budget_bytes(), context.allocated_bytes());
    let sizing = (free, reserve, pending_mtp_bind_bytes);
    let slots = slot_sizing::initial_slots(&options, &geometry, sizing, profile)?;
    let memory = &binding.settings().memory;
    let max_blob = geometry.max_blob;
    let plan =
        slot_sizing::size_plan(context, (&options, profile), (geometry, slots, reserve), memory.per_layer_sized)?;
    if plan.slots == 0 {
        return Ok(None);
    }
    let retry = slot_sizing::Retry::of(&options, (reserve, max_blob), memory);
    slot_sizing::open_with_retry(context, &retry, plan)
}

mod slot_sizing;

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

    /// The failed 5090 run (slots-noseed-r2): 23,633 MiB free on the card, 7,650 MiB already charged, a 30 GiB budget,
    /// reserves 700 + 130.
    /// Sized from the card the cache took 22,765 MiB and left 305 MiB of budget for the first chunk's lazy buffers;
    /// sized from the room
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
    fn layer_bytes() -> Vec<usize> {
        let mut b = vec![2_000_000usize; 48];
        b[3] = 2_660_000;
        b[47] = 1_500_000;
        b
    }
    fn flash() -> RoutedShape {
        RoutedShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims())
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
        let mut plan =
            Plan { slots: sizes.len(), sizes, blob: 2_660_000, shape: flash(), layers: Some((quota, lb.clone())) };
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
    #[test]
    fn a_qwen4_plan_owns_forty_layers_and_caps_the_quota_at_its_256_experts() {
        let qwen4 = RoutedShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        let lb = vec![1_500_000usize; qwen4.layers];
        let sizes = Plan::per_layer_sizes(3, &lb).unwrap();
        assert_eq!(sizes.len(), 3 * 40);
        let mut plan = Plan { slots: sizes.len(), sizes, blob: 1_500_000, shape: qwen4, layers: Some((3, lb)) };
        // far more room than 256 slots of every layer: the quota stops at the experts of a layer
        assert!(plan.shrink_to(usize::MAX / 4).unwrap());
        assert_eq!(plan.slots, 256 * 40);
        assert_eq!(plan.layers.as_ref().map(|(quota, _)| *quota), Some(256));
    }
    fn qwen4_geometry(layer_bytes: Vec<usize>) -> Geometry {
        let max_blob = *layer_bytes.iter().max().unwrap();
        Geometry { shape: RoutedShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims()), layer_bytes, max_blob }
    }
    #[test]
    fn the_everything_resident_set_is_every_pair_layer_by_layer_in_expert_order() {
        let shape = RoutedShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        let all = OriginalRankedExperts::all(shape);
        assert_eq!(all.pairs().len(), 40 * 256);
        assert_eq!((all.pairs()[0], all.pairs()[255], all.pairs()[256]), ((0, 0), (0, 255), (1, 0)));
        assert_eq!(all.pairs()[40 * 256 - 1], (39, 255));
        assert_eq!(all.requested_slots() as usize, 40 * 256);
    }
    #[test]
    fn every_expert_is_counted_in_a_slot_of_its_own_layers_size_and_the_tail_holds_the_prompt_bytes() {
        let mut layer_bytes = vec![1_300_000usize; 40];
        layer_bytes[1] = 1_000_000;
        let geometry = qwen4_geometry(layer_bytes);
        let aligned = |bytes: usize| align(bytes).unwrap();
        let sum: usize = geometry.layer_bytes.iter().map(|&b| aligned(b)).sum();
        assert_eq!(geometry.experts_bytes().unwrap(), sum * 256);
        assert_eq!(geometry.tail_slots(0), 0);
        // whole slots of the largest blob that cover the bytes, plus one spare for the rounding
        assert_eq!(geometry.tail_slots(555 << 20), (555usize << 20).div_ceil(1_300_000) + 1);
        assert!(geometry.tail_slots(555 << 20) * geometry.max_blob > 555 << 20);
    }
}
