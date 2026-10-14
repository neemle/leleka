//! Literal Strata adaptive policy metadata; never a device or completion certificate.
//! Provenance: attested generate.cpp 14cf46dc (serve adapt/apply_pending).
use super::cache_profile::{HOST_CAP, PrefixPlan, ProfileLimits, RankedProfile};
use super::{Error, Result};
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;

pub(super) const LAYERS: usize = 48;
pub(super) const EXPERTS: usize = 512;
const CELLS: usize = LAYERS * EXPERTS;
pub(super) const ADAPT_EVERY: u64 = 4;
pub(super) const ADAPT_SWAPS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Swap {
    pub(super) gain: f32,
    pub(super) layer: u32,
    pub(super) incoming: u32,
    pub(super) outgoing: u32,
    pub(super) slot: usize,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub(super) keys: [MoeWeightDescriptor; 3],
    pub(super) bytes: usize,
}
/// All storage is bounded and reserved before any numeric/device consumer.
/// `resident` names metadata slots only. The cache adapter must separately own
/// the genuine whole weight buffers; no caller receives a raw slot capability.
pub(super) struct AdaptivePolicy {
    usage: Vec<f32>,
    resident: Vec<i32>,
    slots: Vec<Slot>,
    candidates: Vec<(f32, u32)>,
    victims: Vec<(f32, u32)>,
    ranked: Vec<Swap>,
    pending: Vec<Swap>,
    rounds: u64,
    template: [[MoeWeightDescriptor; 3]; LAYERS],
    charged_bytes: usize,
    metadata_bytes: usize,
}
fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    Ok(v)
}
fn cell(layer: u32, expert: u32) -> Result<usize> {
    if layer as usize >= LAYERS || expert as usize >= EXPERTS {
        return Err(Error::InvalidExpert);
    }
    Ok(layer as usize * EXPERTS + expert as usize)
}
fn blob_bytes(keys: &[MoeWeightDescriptor; 3]) -> Result<usize> {
    let layer = keys[0].layer;
    let expert = keys[0].expert.ok_or(Error::InvalidExpert)?;
    cell(layer, expert)?;
    let mut bytes = 0usize;
    for (role, key) in keys.iter().enumerate() {
        let (rows, columns) = if role == 2 { (2560, 640) } else { (640, 2560) };
        if key.layer != layer || key.expert != Some(expert) || key.role as usize != role
            || (key.rows, key.columns) != (rows, columns) || key.bytes == 0
            || key.bytes % 256 != 0
            || if role == 2 { !matches!(key.raw_kind, 20 | 42) }
                else { !matches!(key.raw_kind, 18 | 21 | 22 | 23) }
        {
            return Err(Error::InvalidDimension);
        }
        bytes = bytes.checked_add(key.bytes).ok_or(Error::Overflow)?;
    }
    // Original NativeFmt has one common Gate/Up format per layer.
    if keys[0].raw_kind != keys[1].raw_kind || keys[0].bytes != keys[1].bytes {
        return Err(Error::InvalidDimension);
    }
    Ok(bytes)
}
impl AdaptivePolicy {
    /// Caller supplies actual bound descriptors, never arbitrary ready weights.
    /// Real Context/free/typed snapshots form limits. This does not upload or
    /// certify weights; the subsequent real slot constructor must verify them.
    pub(super) fn new(
        profile: &RankedProfile,
        template: [[MoeWeightDescriptor; 3]; LAYERS],
        limits: ProfileLimits,
    ) -> Result<Self> {
        let mut charges = [[0usize; 3]; LAYERS];
        for (layer, keys) in template.iter().enumerate() {
            if keys[0].layer as usize != layer || keys[0].expert != Some(0) {
                return Err(Error::IdentityMismatch);
            }
            blob_bytes(keys)?;
            charges[layer] = keys.map(|key| key.bytes);
        }
        // Same full expert ranked prefix and existing 24GiB/physical/typed/
        // window/largest-triplet/128MiB subtraction. Raw native slots do not
        // borrow the unrelated padded MMQ layout's charges.
        let plan = PrefixPlan::new(profile, &charges, limits)?;
        let mut usage = reserve(CELLS)?;
        usage.resize(CELLS, 0.0);
        let mut resident = reserve(CELLS)?;
        resident.resize(CELLS, -1);
        let mut slots = reserve(plan.prefix)?;
        for &(layer, expert) in &profile.ordered_pairs()[..plan.prefix] {
            let mut keys = template[usize::from(layer)];
            for key in &mut keys { key.expert = Some(u32::from(expert)); }
            let bytes = blob_bytes(&keys)?;
            let index = cell(u32::from(layer), u32::from(expert))?;
            if resident[index] != -1 { return Err(Error::IdentityMismatch); }
            resident[index] = i32::try_from(slots.len()).map_err(|_| Error::Overflow)?;
            slots.push(Slot { keys, bytes });
        }
        let candidates = reserve(EXPERTS)?;
        let victims = reserve(EXPERTS)?;
        let ranked = reserve(CELLS)?;
        let pending = reserve(ADAPT_SWAPS)?;
        let mut owner = Self { usage, resident, slots, candidates, victims, ranked, pending,
            rounds: 0, template, charged_bytes: plan.charged_bytes, metadata_bytes: 0 };
        let mut metadata = std::mem::size_of::<Self>();
        for bytes in [owner.usage.capacity() * std::mem::size_of::<f32>(),
            owner.resident.capacity() * std::mem::size_of::<i32>(),
            owner.slots.capacity() * std::mem::size_of::<Slot>(),
            owner.candidates.capacity() * std::mem::size_of::<(f32, u32)>(),
            owner.victims.capacity() * std::mem::size_of::<(f32, u32)>(),
            owner.ranked.capacity() * std::mem::size_of::<Swap>(),
            owner.pending.capacity() * std::mem::size_of::<Swap>()] {
            metadata = metadata.checked_add(bytes).ok_or(Error::Overflow)?;
        }
        if metadata > HOST_CAP { return Err(Error::InputAllocation); }
        owner.metadata_bytes = metadata;
        Ok(owner)
    }
    pub(super) fn metadata_bytes(&self) -> usize { self.metadata_bytes }
    pub(super) fn charged_bytes(&self) -> usize { self.charged_bytes }
    pub(super) fn initial_slots(&self) -> &[Slot] { &self.slots }
    pub(super) fn resident_slot(&self, layer: u32, expert: u32) -> Result<Option<usize>> {
        let slot = self.resident[cell(layer, expert)?];
        if slot < 0 { return Ok(None); }
        let slot = slot as usize;
        let key = self.slots.get(slot).ok_or(Error::IdentityMismatch)?.keys[0];
        if key.layer != layer || key.expert != Some(expert) { return Err(Error::IdentityMismatch); }
        Ok(Some(slot))
    }
    /// Exactly one increment per actual routed occurrence, including repeated
    /// expert IDs on different rows. No matrix-hit/miss or accepted-only proxy.
    pub(super) fn observe(&mut self, layer: u32, experts: &[u32]) -> Result<()> {
        if experts.is_empty() || experts.len() > 640 { return Err(Error::InvalidDimension); }
        for &expert in experts { cell(layer, expert)?; }
        // Admission is atomic even near the floating-point domain boundary.
        for &expert in experts {
            if !(self.usage[cell(layer, expert)?] + experts.len() as f32).is_finite() { return Err(Error::NonFinite); }
        }
        for &expert in experts { self.usage[cell(layer, expert)?] += 1.0; }
        Ok(())
    }
    /// Called only after the actual verifier completed, before commit/draft,
    /// as generate.cpp does. Rounds persist across requests; model reset does
    /// not reset this immutable expert cache policy.
    pub(super) fn completed_window(&mut self) -> Result<&[Swap]> {
        self.rounds = self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        self.ranked.clear();
        if !self.rounds.is_multiple_of(ADAPT_EVERY) || !self.pending.is_empty() {
            return Ok(&self.ranked);
        }
        for layer in 0..LAYERS {
            self.candidates.clear(); self.victims.clear();
            for expert in 0..EXPERTS {
                let index = layer * EXPERTS + expert;
                let value = self.usage[index];
                if !value.is_finite() { return Err(Error::NonFinite); }
                if self.resident[index] < 0 {
                    if value >= 2.0 { self.candidates.push((value, expert as u32)); }
                } else { self.victims.push((value, expert as u32)); }
            }
            self.candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            self.victims.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (&candidate, &victim) in self.candidates.iter().zip(&self.victims) {
                if candidate.0 < victim.0 + 1.5 { break; }
                let slot = self.resident[layer * EXPERTS + victim.1 as usize];
                if slot < 0 { return Err(Error::IdentityMismatch); }
                self.ranked.push(Swap { gain: candidate.0 - victim.0, layer: layer as u32,
                    incoming: candidate.1, outgoing: victim.1, slot: slot as usize });
            }
        }
        self.ranked.sort_unstable_by(|a, b| b.gain.total_cmp(&a.gain));
        self.ranked.truncate(ADAPT_SWAPS);
        Ok(&self.ranked)
    }
    pub(super) fn incoming_keys(&self, swap: Swap) -> Result<[MoeWeightDescriptor; 3]> {
        self.validate_swap(swap)?;
        let mut keys = self.template[swap.layer as usize];
        for key in &mut keys { key.expert = Some(swap.incoming); }
        if blob_bytes(&keys)? != self.slots[swap.slot].bytes { return Err(Error::IdentityMismatch); }
        Ok(keys)
    }
    fn validate_swap(&self, swap: Swap) -> Result<()> {
        if !swap.gain.is_finite() || swap.gain < 1.5 || swap.incoming == swap.outgoing
            || self.resident_slot(swap.layer, swap.outgoing)? != Some(swap.slot)
            || self.resident_slot(swap.layer, swap.incoming)?.is_some()
            || !self.ranked.contains(&swap)
        { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    /// PRIVATE adapter seam, only after the real driver took ownership of the
    /// entire selected slot batch. Incoming and outgoing both CPU until genuine
    /// event completion. Not exposed as an external launch/ready certificate.
    pub(super) fn mark_enqueued(&mut self, swaps: &[Swap]) -> Result<()> {
        if !self.pending.is_empty() || swaps.len() > ADAPT_SWAPS { return Err(Error::IdentityMismatch); }
        for (index, &swap) in swaps.iter().enumerate() {
            self.validate_swap(swap)?;
            if swaps[..index].iter().any(|s| s.slot == swap.slot
                || (s.layer == swap.layer && (s.incoming == swap.incoming || s.outgoing == swap.outgoing)))
            { return Err(Error::IdentityMismatch); }
        }
        for &swap in swaps {
            self.resident[cell(swap.layer, swap.outgoing)?] = -1;
            self.pending.push(swap);
        }
        // Source decays on a due scheduling round, including zero swaps. It
        // does not decay while the previous pending batch is still in flight.
        for value in &mut self.usage { *value *= 0.7; }
        Ok(())
    }
    /// Must be invoked ONLY by the owning adapter after consuming the opaque
    /// successful driver receipt. Metadata alone cannot certify event success.
    pub(super) fn publish_completed(&mut self, index: usize) -> Result<()> {
        let swap = *self.pending.get(index).ok_or(Error::IdentityMismatch)?;
        if self.resident[cell(swap.layer, swap.incoming)?] != -1
            || self.resident[cell(swap.layer, swap.outgoing)?] != -1
            || self.slots[swap.slot].keys[0].expert != Some(swap.outgoing)
        { return Err(Error::IdentityMismatch); }
        let mut keys = self.template[swap.layer as usize];
        for key in &mut keys { key.expert = Some(swap.incoming); }
        self.slots[swap.slot].keys = keys;
        self.resident[cell(swap.layer, swap.incoming)?] = swap.slot as i32;
        self.pending.remove(index);
        Ok(())
    }
}

#[cfg(test)]
#[path = "cache_strata_adaptive_sdet.rs"]
mod tests;

use super::{CachedMoeMatrix, WORKING_RESERVE, binding_error, driver_error};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, MoeExpertWeights,
    MoeExpertSelection, MoeMatrixRole};
use leleka_cuda_driver::{Context, DeviceBuffer, PendingOwnedCopy, CompletedOwnedCopy, OwnedCopyPoll};

struct Transfer<'ctx> {
    swap: Swap,
    pending: Option<PendingOwnedCopy<'ctx>>,
    complete: Option<CompletedOwnedCopy<'ctx>>,
}
/// Actor-confined actual triplet slots. Three genuine whole raw buffers replace
/// Strata's single arena allocation; no fabricated subspan or Dual owner.
pub(super) struct AdaptiveCache<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    policy: AdaptivePolicy,
    buffers: Vec<Option<[DeviceBuffer<'ctx>; 3]>>,
    transfers: Vec<Transfer<'ctx>>,
    failed: bool,
    uploads: u64,
    swaps: u64,
    swap_uploads: u64,
    occurrences: u64,
    hits: u64,
    misses: u64,
}
impl<'ctx> AdaptiveCache<'ctx> {
    pub(super) fn preload(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, profile: &RankedProfile,
        template: [[MoeWeightDescriptor; 3]; LAYERS], limits: ProfileLimits,
        shared_bytes: usize, external_metadata: usize,
    ) -> Result<Self> {
        let largest = template.iter().try_fold(0usize, |max, keys| {
            Ok::<_, Error>(max.max(blob_bytes(keys)?))
        })?;
        let spill_reserve = limits.window_spill.checked_add(largest).ok_or(Error::Overflow)?;
        let policy = AdaptivePolicy::new(profile, template, limits)?;
        let mut buffers = reserve(policy.initial_slots().len())?;
        buffers.resize_with(policy.initial_slots().len(), || None);
        let transfers = reserve(ADAPT_SWAPS)?;
        let metadata = policy.metadata_bytes()
            .checked_add(buffers.capacity() * std::mem::size_of::<Option<[DeviceBuffer<'ctx>; 3]>>())
            .and_then(|n| n.checked_add(transfers.capacity() * std::mem::size_of::<Transfer<'ctx>>()))
            .and_then(|n| n.checked_add(external_metadata)).ok_or(Error::Overflow)?;
        if metadata > HOST_CAP { return Err(Error::InputAllocation); }
        let mut owner = Self { binding: binding.identity(), context, policy, buffers,
            transfers, failed: false, uploads: 0, swaps: 0, swap_uploads: 0, occurrences: 0, hits: 0, misses: 0 };
        let operation = (|| {
            for slot in 0..owner.buffers.len() {
                let keys = owner.policy.slots[slot].keys;
                owner.revalidate_keys(binding, keys)?;
                let mut loaded: [Option<DeviceBuffer<'ctx>>; 3] = std::array::from_fn(|_| None);
                let load = (|| {
                    for (role, key) in keys.iter().copied().enumerate() {
                        // Future whole slot plus fixed spill is never credited as
                        // already free. Actual typed/physical snapshots each role.
                        let remaining = keys[role..].iter().try_fold(0usize, |n, k|
                            n.checked_add(k.bytes).ok_or(Error::Overflow))?;
                        let required = remaining.checked_add(spill_reserve)
                            .and_then(|n| n.checked_add(WORKING_RESERVE)).ok_or(Error::Overflow)?;
                        let (free, _) = context.memory_info().map_err(driver_error)?;
                        if required > free || context.allocated_bytes().checked_add(required)
                            .is_none_or(|n| n > context.budget_bytes())
                            || shared_bytes.checked_add(owner.policy.charged_bytes())
                                .and_then(|n| n.checked_add(spill_reserve))
                                .is_none_or(|n| n > super::MAIN_LIMIT)
                        { return Err(Error::InputAllocation); }
                        let raw = binding.moe_preload_block(key).map_err(binding_error)?;
                        if raw.len() != key.bytes { return Err(Error::InvalidDimension); }
                        let mut buffer = context.allocate(key.bytes).map_err(driver_error)?;
                        if let Err(primary) = buffer.copy_from(&raw).map_err(driver_error) {
                            if buffer.release().is_err() { owner.failed = true; }
                            return Err(primary);
                        }
                        loaded[role] = Some(buffer);
                        owner.uploads = owner.uploads.checked_add(key.bytes as u64).ok_or(Error::Overflow)?;
                    }
                    Ok(())
                })();
                if let Err(primary) = load {
                    for buffer in loaded.into_iter().rev().flatten() {
                        if buffer.release().is_err() { owner.failed = true; }
                    }
                    return Err(primary);
                }
                owner.buffers[slot] = Some(loaded.map(Option::unwrap));
            }
            owner.validate(binding)
        })();
        if let Err(primary) = operation { let _ = owner.close(); return Err(primary); }
        Ok(owner)
    }
    pub(super) fn validate(&self, binding: &ModelBinding) -> Result<()> {
        if self.failed || self.context.is_poisoned() { return Err(Error::CudaExecution); }
        if !self.binding.matches(&binding.identity()) { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    fn revalidate_keys(&self, binding: &ModelBinding, keys: [MoeWeightDescriptor; 3]) -> Result<()> {
        self.validate(binding)?;
        for (role, key) in keys.into_iter().enumerate() {
            let actual = binding.moe_preload_descriptor(key.layer, key.expert.ok_or(Error::InvalidExpert)?,
                [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down][role]).map_err(binding_error)?;
            if actual != key { return Err(Error::IdentityMismatch); }
        }
        Ok(())
    }
    /// Actual producer-owned selection, observed once per row BEFORE any expert
    /// consumer. Cache hits/matrix-role callbacks must never call this method.
    pub(super) fn observe_row(&mut self, binding: &ModelBinding, weights: &MoeExpertWeights) -> Result<()> {
        self.validate(binding)?;
        let mut ids = [0u32; 10];
        let mut layer = None;
        for (slot, id) in ids.iter_mut().enumerate() {
            let key = binding.moe_weight_descriptor(weights, MoeExpertSelection::Routed { slot },
                MoeMatrixRole::Gate).map_err(binding_error)?;
            if layer.is_some_and(|old| old != key.layer) { return Err(Error::IdentityMismatch); }
            layer = Some(key.layer); *id = key.expert.ok_or(Error::InvalidExpert)?;
        }
        let layer = layer.ok_or(Error::IdentityMismatch)?;
        let mut hits = 0u64;
        for &expert in &ids { hits += u64::from(self.policy.resident_slot(layer, expert)?.is_some()); }
        let occurrences = self.occurrences.checked_add(10).ok_or(Error::Overflow)?;
        let next_hits = self.hits.checked_add(hits).ok_or(Error::Overflow)?;
        let next_misses = self.misses.checked_add(10 - hits).ok_or(Error::Overflow)?;
        self.policy.observe(layer, &ids)?;
        self.occurrences = occurrences; self.hits = next_hits; self.misses = next_misses;
        Ok(())
    }
    /// Missing, in-flight incoming, and evicted outgoing are genuine CPU misses.
    /// This does no source read, upload, eviction, or GPU miss fill.
    pub(super) fn matrix(&self, binding: &ModelBinding, key: MoeWeightDescriptor)
        -> Result<Option<CachedMoeMatrix<'_, 'ctx>>> {
        self.validate(binding)?;
        let expert = key.expert.ok_or(Error::InvalidExpert)?;
        let Some(slot) = self.policy.resident_slot(key.layer, expert)? else { return Ok(None); };
        let keys = self.policy.slots[slot].keys;
        if key.role > 2 || keys[key.role as usize] != key { return Err(Error::IdentityMismatch); }
        let owned = self.buffers[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        let buffer = &owned[key.role as usize];
        if buffer.len() != key.bytes { return Err(Error::IdentityMismatch); }
        Ok(Some(CachedMoeMatrix::Raw(buffer)))
    }
    /// Same verified-window cadence and decision as source, scheduled after
    /// genuine jointcommit/window storage drop before draft in the Rust actor.
    /// This prevents staging overlapping the admitted512MiB target journal.
    /// No unsafe Send/Sync retrofit.
    /// Dedicated actual copy streams permit overlap after the method returns.
    pub(super) fn completed_window(&mut self, binding: &ModelBinding) -> Result<()> {
        self.validate(binding)?;
        let due = self.policy.rounds.checked_add(1).ok_or(Error::Overflow)? % ADAPT_EVERY == 0;
        self.policy.completed_window()?;
        if !due || !self.transfers.is_empty() { return Ok(()); }
        let selected: [Option<Swap>; ADAPT_SWAPS] = std::array::from_fn(|i| self.policy.ranked.get(i).copied());
        // All staged byte owners are reserved before any enqueue. Full actual
        // finite source checks are maintained; bank retains outgoing source too.
        let mut staged = reserve::<(Swap, Vec<(DeviceBuffer<'ctx>, Vec<u8>)>)>(ADAPT_SWAPS)?;
        let mut swaps_vec = reserve::<Swap>(ADAPT_SWAPS)?;
        let mut staged_bytes = 0usize;
        let preparation = (|| {
            for swap in selected.into_iter().flatten() {
                let keys = self.policy.incoming_keys(swap)?;
                self.revalidate_keys(binding, keys)?;
                staged_bytes = staged_bytes.checked_add(blob_bytes(&keys)?).ok_or(Error::Overflow)?;
                if staged_bytes > 512 * 1024 * 1024 { return Err(Error::InputAllocation); }
                let mut raw: [Option<Vec<u8>>; 3] = std::array::from_fn(|_| None);
                for (role, key) in keys.iter().copied().enumerate() {
                    let block = binding.moe_preload_block(key).map_err(binding_error)?;
                    if block.len() != key.bytes { return Err(Error::InvalidDimension); }
                    raw[role] = Some(block.into_vec());
                }
                let mut pairs = reserve(3)?;
                let raw = raw.map(Option::unwrap);
                let owned = self.buffers[swap.slot].take().ok_or(Error::IdentityMismatch)?;
                for (buffer, bytes) in owned.into_iter().zip(raw) {
                    pairs.push((buffer, bytes));
                }
                staged.push((swap, pairs));
                swaps_vec.push(swap);
            }
            Ok(())
        })();
        if let Err(primary) = preparation {
            for (swap, pairs) in staged.drain(..) {
                let mut owned = pairs.into_iter().map(|(buffer, _)| buffer);
                self.buffers[swap.slot] = Some(std::array::from_fn(|_| owned.next().unwrap()));
            }
            return Err(primary);
        }
        if let Err(primary) = self.policy.mark_enqueued(&swaps_vec) {
            self.failed = true;
            for (_, pairs) in staged.drain(..) {
                for (buffer, _) in pairs.into_iter().rev() { let _ = buffer.release(); }
            }
            return Err(primary);
        }
        let mut primary = None;
        for (swap, pairs) in staged.drain(..) {
            if primary.is_some() {
                for (buffer, _) in pairs.into_iter().rev() { let _ = buffer.release(); }
                continue;
            }
            match self.context.copy_owned_batch_async(pairs).map_err(driver_error) {
                Ok(pending) => self.transfers.push(Transfer { swap, pending: Some(pending), complete: None }),
                Err(error) => { self.failed = true; primary = Some(error); }
            }
        }
        if let Some(primary) = primary { return Err(primary); }
        Ok(())
    }
    /// Query actual driver events. A completed owner is retained privately until
    /// every transfer in the round completes, matching source's batch event.
    pub(super) fn poll(&mut self, binding: &ModelBinding, wait: bool) -> Result<()> {
        self.validate(binding)?;
        let operation = (|| {
            // Admit every success counter before any incoming publication.
            let next_swaps = self.swaps.checked_add(self.transfers.len() as u64).ok_or(Error::Overflow)?;
            let next_uploads = self.transfers.iter().try_fold(self.swap_uploads, |n, transfer|
                n.checked_add(self.policy.slots[transfer.swap.slot].bytes as u64).ok_or(Error::Overflow))?;
            for transfer in &mut self.transfers {
                if let Some(pending) = transfer.pending.take() {
                    if wait { transfer.complete = Some(pending.wait().map_err(driver_error)?); }
                    else {
                        match pending.poll().map_err(driver_error)? {
                            OwnedCopyPoll::Pending(owner) => transfer.pending = Some(owner),
                            OwnedCopyPoll::Complete(receipt) => transfer.complete = Some(receipt),
                        }
                    }
                }
            }
            if self.transfers.iter().any(|t| t.complete.is_none()) { return Ok(()); }
            if self.transfers.iter().any(|t| t.complete.as_ref().is_none_or(|receipt| receipt.len() != 3)) {
                return Err(Error::IdentityMismatch);
            }
            for swap in &self.policy.pending {
                if self.policy.resident[cell(swap.layer, swap.incoming)?] != -1
                    || self.policy.resident[cell(swap.layer, swap.outgoing)?] != -1
                    || self.policy.slots[swap.slot].keys[0].expert != Some(swap.outgoing) {
                    return Err(Error::IdentityMismatch);
                }
            }
            for transfer in self.transfers.drain(..) {
                let receipt = transfer.complete.ok_or(Error::IdentityMismatch)?;
                if receipt.len() != 3 {
                    for (buffer, _) in receipt.into_pairs().into_iter().flatten() { let _ = buffer.release(); }
                    return Err(Error::IdentityMismatch);
                }
                let mut pairs = receipt.into_pairs();
                let buffers = [pairs[0].take().ok_or(Error::IdentityMismatch)?.0,
                    pairs[1].take().ok_or(Error::IdentityMismatch)?.0,
                    pairs[2].take().ok_or(Error::IdentityMismatch)?.0];
                if buffers.iter().zip(self.policy.slots[transfer.swap.slot].keys)
                    .any(|(buffer, key)| buffer.len() != key.bytes)
                {
                    for buffer in buffers.into_iter().rev() { let _ = buffer.release(); }
                    return Err(Error::IdentityMismatch);
                }
                // Genuine receipt is consumed and whole buffers installed before
                // metadata incoming publication. No fake external Ready bit.
                self.buffers[transfer.swap.slot] = Some(buffers);
                self.policy.publish_completed(0)?;

            }
            self.swaps = next_swaps; self.swap_uploads = next_uploads;
            self.validate(binding)
        })();
        if operation.is_err() { self.failed = true; }
        operation
    }
    pub(super) fn witness(&self, binding: &ModelBinding) -> Result<AdaptiveWitness> {
        self.validate(binding)?;
        Ok(AdaptiveWitness { initial_slots: self.buffers.len(), resident_slots: self.policy.resident.iter().filter(|s| **s >= 0).count(),
            pending_swaps: self.transfers.len(), verified_windows: self.policy.rounds,
            routed_occurrences: self.occurrences, resident_occurrences: self.hits, cpu_occurrences: self.misses,
            preload_upload_bytes: self.uploads, completed_swap_upload_bytes: self.swap_uploads,
            completed_swaps: self.swaps, raw_slot_bytes: self.policy.charged_bytes() })
    }
    pub(super) fn charged_bytes(&self) -> usize { self.policy.charged_bytes() }
    pub(super) fn close(mut self) -> Result<()> {
        let mut failed = self.failed;
        for transfer in self.transfers.drain(..) {
            if let Some(pending) = transfer.pending { failed |= pending.close().is_err(); }
            if let Some(complete) = transfer.complete {
                for (buffer, _) in complete.into_pairs().into_iter().flatten() {
                    failed |= buffer.release().is_err();
                }
            }
        }
        for buffers in self.buffers.drain(..).flatten() {
            for buffer in buffers.into_iter().rev() { failed |= buffer.release().is_err(); }
        }
        if failed { Err(Error::CudaExecution) } else { Ok(()) }
    }
}

pub(super) fn transfer_metadata_bound() -> usize {
    ADAPT_SWAPS * std::mem::size_of::<Transfer<'static>>()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdaptiveWitness {
    pub(crate) initial_slots: usize,
    pub(crate) resident_slots: usize,
    pub(crate) pending_swaps: usize,
    pub(crate) verified_windows: u64,
    pub(crate) routed_occurrences: u64,
    pub(crate) resident_occurrences: u64,
    pub(crate) cpu_occurrences: u64,
    pub(crate) preload_upload_bytes: u64,
    pub(crate) completed_swap_upload_bytes: u64,
    pub(crate) completed_swaps: u64,
    pub(crate) raw_slot_bytes: usize,
}
