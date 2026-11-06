//! The adaptive prompt layer walk over staged and resident experts (STRA-338 size: extract-method only).

#[allow(unused_imports)]
use super::*;

/// Fixed metadata, independent of route frequency: which experts are resident and which miss.
pub(super) struct Classified {
    pub(super) resident: [bool; 512],
    pub(super) misses: [usize; 512],
    pub(super) miss_count: usize,
    pub(super) maximum_charge: usize,
}

/// The occupied ephemeral staging slots and the next miss to stage.
pub(super) struct SlotState {
    pub(super) slots: [Option<usize>; 16],
    pub(super) next: usize,
    pub(super) capacity: usize,
}

/// The experts gathered for the next numerical run.
pub(super) struct Batch {
    pub(super) experts: [usize; 16],
    pub(super) count: usize,
    pub(super) consumed: usize,
}

/// The sealed layer rows and expert groups one adaptive prompt layer walks.
pub(super) struct Walk<'a, 't, 'ctx> {
    pub(super) txn: &'a QwenChunkTxn<'t, 'ctx>,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) groups: &'a [Vec<Pair>],
}

impl<'a, 'ctx> Walk<'a, '_, 'ctx> {
    /// Genuine padded destinations coexist with all actual staging/resident owners. The cache guard adds the
    /// unchanged independent 128MiB reserve. Returns the slot waiter and the empty slot state.
    pub(super) fn open_staging(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        maximum_charge: usize,
    ) -> Result<(impl FnMut(usize) -> Result<()> + 'a, SlotState)> {
        cache.reserve_mmq_transient(self.binding, self.context, maximum_charge)?;
        let owner = cache.ephemeral_routed_owner(self.binding, self.context)?;
        let capacity = owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.slot_count();
        if !matches!(capacity, 2 | 8 | 16) {
            return Err(Error::IdentityMismatch);
        }
        let binding = self.binding;
        let wait = move |slot: usize| -> Result<()> {
            owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.wait(slot, binding)?;
            Ok(())
        };
        Ok((wait, SlotState { slots: [None; 16], next: 0, capacity }))
    }

    /// Every miss must have been staged and consumed; then the source scope ends and the model is revalidated.
    pub(super) fn finish(
        &self,
        source: OriginalMmqLayer<'_, 'ctx>,
        cache: &MoeWeightCache<'ctx>,
        classified: &Classified,
        state: &SlotState,
    ) -> Result<()> {
        if state.next != classified.miss_count || state.slots[..state.capacity].iter().any(Option::is_some) {
            return Err(Error::IdentityMismatch);
        }
        source.finish().map_err(mmq_error)?;
        cache.validate(self.binding, self.context)
    }

    pub(super) fn used(&self) -> impl Iterator<Item = (usize, &Vec<Pair>)> {
        self.groups.iter().enumerate().filter(|(_, pairs)| !pairs.is_empty())
    }

    /// Authenticate every actual row/group before the first device command.
    /// Frequency/event policy still runs at its original point below.
    pub(super) fn authenticate(&self, packets: &SlotPacks<'_, '_, 'ctx>) -> Result<()> {
        for (index, row) in self.rows.iter().enumerate() {
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, row)?;
        }
        for (expert, pairs) in self.used() {
            let _ = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
        }
        Ok(())
    }

    pub(super) fn observe_rows(&self, cache: &mut MoeWeightCache<'ctx>) -> Result<()> {
        cache.poll_strata_adaptive(self.binding, false)?;
        for (index, row) in self.rows.iter().enumerate() {
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, row)?;
            cache.observe_strata_adaptive_row(self.binding, &row.row().weights)?;
        }
        Ok(())
    }

    /// No logical residency entry is minted: true means the real adaptive owner can loan the triplet.
    pub(super) fn classify(
        &self,
        cache: &MoeWeightCache<'ctx>,
        packets: &SlotPacks<'_, '_, 'ctx>,
    ) -> Result<Classified> {
        let mut out = Classified { resident: [false; 512], misses: [0; 512], miss_count: 0, maximum_charge: 0 };
        for (expert, pairs) in self.used() {
            let _ = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
            let first = pairs[0];
            let row = self.rows.get(first.row).ok_or(Error::IdentityMismatch)?;
            out.maximum_charge = out.maximum_charge.max(self.expert_charge(row, &first, expert)?);
            let selection = MoeExpertSelection::Routed { slot: first.slot };
            out.resident[expert] = cache.strata_adaptive_resident(self.binding, &row.row().weights, selection)?;
            if !out.resident[expert] {
                out.misses[out.miss_count] = expert;
                out.miss_count += 1;
            }
        }
        Ok(out)
    }

    /// The Gate/Up/Down bytes of one expert, after every descriptor names this layer and expert.
    pub(super) fn expert_charge(&self, row: &ChunkFfnRow, first: &Pair, expert: usize) -> Result<usize> {
        let mut charge = 0usize;
        for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
            let selection = MoeExpertSelection::Routed { slot: first.slot };
            let key = self.binding.moe_weight_descriptor(&row.row().weights, selection, role).map_err(binding_error)?;
            if key.layer != self.layer.get() || key.expert != Some(expert as u32) {
                return Err(Error::IdentityMismatch);
            }
            let (_, bytes) = original_dual_layout(key)?.ok_or(Error::InvalidDimension)?;
            charge = charge.checked_add(bytes).ok_or(Error::Overflow)?;
        }
        Ok(charge)
    }

    pub(super) fn stage_miss(
        &self,
        cache: &MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        expert: usize,
        slot: usize,
    ) -> Result<()> {
        stage(cache, self.context, self.binding, self.rows, &self.groups[expert], slot, cancelled)
    }

    /// The first staging wave: one miss per slot.
    pub(super) fn fill_slots(
        &self,
        cache: &MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        classified: &Classified,
        state: &mut SlotState,
    ) -> Result<()> {
        for slot in 0..state.capacity {
            if state.next == classified.miss_count {
                break;
            }
            let expert = classified.misses[state.next];
            self.stage_miss(cache, cancelled, expert, slot)?;
            state.slots[slot] = Some(expert);
            state.next += 1;
        }
        Ok(())
    }

    /// Literal prompt order: residents and staged misses share one ID walk. The real bank retains gathered bytes
    /// until the <=16-expert numerical run.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn walk(
        &self,
        source: &mut OriginalMmqLayer<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        packets: &mut SlotPacks<'_, '_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        wait: &mut impl FnMut(usize) -> Result<()>,
        classified: &Classified,
        state: &mut SlotState,
        used_count: usize,
    ) -> Result<()> {
        let mut batch = Batch { experts: [0; 16], count: 0, consumed: 0 };
        for (expert, pairs) in self.used() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let slot = self.wait_slot(wait, classified, state, expert)?;
            self.gather_expert(expert, pairs, cache, source, packets, slot, cancelled)?;
            batch.experts[batch.count] = expert;
            batch.count += 1;
            batch.consumed += 1;
            if batch.count == 16 || batch.consumed == used_count {
                self.run_batch(source, cache, packets, cancelled, &mut batch)?;
            }
            self.refill(cache, cancelled, classified, state, slot)?;
        }
        Ok(())
    }

    /// A resident expert needs no slot; a miss waits for its staged slot.
    pub(super) fn wait_slot(
        &self,
        wait: &mut impl FnMut(usize) -> Result<()>,
        classified: &Classified,
        state: &SlotState,
        expert: usize,
    ) -> Result<Option<usize>> {
        if classified.resident[expert] {
            return Ok(None);
        }
        let slots = &state.slots[..state.capacity];
        let slot = slots.iter().position(|entry| *entry == Some(expert)).ok_or(Error::IdentityMismatch)?;
        wait(slot)?;
        Ok(Some(slot))
    }

    pub(super) fn run_batch(
        &self,
        source: &mut OriginalMmqLayer<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        packets: &mut SlotPacks<'_, '_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        batch: &mut Batch,
    ) -> Result<()> {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        {
            let finite = source.run_group().map_err(mmq_error)?;
            for (group_index, expert) in batch.experts[..batch.count].iter().copied().enumerate() {
                let pairs = &self.groups[expert];
                let origin = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
                // Each genuine source scope was explicitly finished after its completed gather. Revalidate current
                // model/context before the actual packet owner publishes coverage.
                let copy = |destinations: &mut [(u32, &mut DeviceBuffer<'ctx>, u32)]| {
                    finite.copy_expert_down_columns_to_slots(group_index, destinations).map_err(mmq_error)?;
                    cache.validate(self.binding, self.context)
                };
                packets.copy_group(&origin, copy, cancelled)?;
            }
        }
        source.finish_group().map_err(mmq_error)?;
        batch.count = 0;
        Ok(())
    }

    /// The consumed slot is freed and immediately restaged with the next miss.
    pub(super) fn refill(
        &self,
        cache: &MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        classified: &Classified,
        state: &mut SlotState,
        slot: Option<usize>,
    ) -> Result<()> {
        let Some(slot) = slot else {
            return Ok(());
        };
        state.slots[slot] = None;
        if state.next < classified.miss_count {
            let expert = classified.misses[state.next];
            self.stage_miss(cache, cancelled, expert, slot)?;
            state.slots[slot] = Some(expert);
            state.next += 1;
        }
        Ok(())
    }
}

fn stage(
    cache: &MoeWeightCache<'_>,
    context: &Context<'_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    slot: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    let first = pairs.first().ok_or(Error::IdentityMismatch)?;
    let row = rows.get(first.row).ok_or(Error::IdentityMismatch)?;
    let members = [(&row.row().weights, first.slot)];
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    binding.with_moe_routed_source(&members, binding_error, |source| {
        owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.stage(slot, binding, source, 0)
    })
}
