//! `AdaptivePolicy`, the pure frequency policy of the Strata adaptive cache: usage counters, the resident map and the
//! initial slots of the ranked prefix, then swap selection per verified window (candidates used twice or more
//! against the coldest residents). Holds metadata only; the adapter owns the buffers and confirms every transfer.

use super::{
    ADAPT_EVERY, ADAPT_SWAPS, AdaptivePolicy, CELLS, EXPERTS, Error, HOST_CAP, LAYERS, MoeWeightDescriptor, PrefixPlan,
    ProfileLimits, RankedProfile, Result, Slot, Swap,
};

pub(super) fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    Ok(v)
}
pub(super) fn cell(layer: u32, expert: u32) -> Result<usize> {
    if layer as usize >= LAYERS || expert as usize >= EXPERTS {
        return Err(Error::InvalidExpert);
    }
    Ok(layer as usize * EXPERTS + expert as usize)
}
fn blob_key_identity_ok(key: &MoeWeightDescriptor, layer: u32, expert: u32, role: usize) -> bool {
    key.layer == layer && key.expert == Some(expert) && key.role as usize == role
}
fn blob_key_shape_ok(key: &MoeWeightDescriptor, role: usize) -> bool {
    let (rows, columns) = if role == 2 { (2560, 640) } else { (640, 2560) };
    let kind_ok = if role == 2 { matches!(key.raw_kind, 20 | 42) } else { matches!(key.raw_kind, 18 | 21 | 22 | 23) };
    (key.rows, key.columns) == (rows, columns) && key.bytes != 0 && key.bytes.is_multiple_of(256) && kind_ok
}
pub(super) fn blob_bytes(keys: &[MoeWeightDescriptor; 3]) -> Result<usize> {
    let layer = keys[0].layer;
    let expert = keys[0].expert.ok_or(Error::InvalidExpert)?;
    cell(layer, expert)?;
    let mut bytes = 0usize;
    for (role, key) in keys.iter().enumerate() {
        if !blob_key_identity_ok(key, layer, expert, role) || !blob_key_shape_ok(key, role) {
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
fn swaps_conflict(a: &Swap, b: &Swap) -> bool {
    a.slot == b.slot || (a.layer == b.layer && (a.incoming == b.incoming || a.outgoing == b.outgoing))
}
/// Usage counters, residency map and the initial slots of the ranked prefix.
struct InitialSlots {
    usage: Vec<f32>,
    resident: Vec<i32>,
    slots: Vec<Slot>,
}

impl AdaptivePolicy {
    /// Caller supplies actual bound descriptors, never arbitrary ready weights.
    /// Real Context/free/typed snapshots form limits. This does not upload or
    /// certify weights; the subsequent real slot constructor must verify them.
    pub(in super::super) fn new(
        profile: &RankedProfile,
        template: [[MoeWeightDescriptor; 3]; LAYERS],
        limits: ProfileLimits,
    ) -> Result<Self> {
        let charges = Self::template_charges(&template)?;
        // Same full expert ranked prefix and existing 24GiB/physical/typed/
        // window/largest-triplet/128MiB subtraction. Raw native slots do not
        // borrow the unrelated padded MMQ layout's charges.
        let plan = PrefixPlan::new(profile, &charges, limits)?;
        let InitialSlots { usage, resident, slots } = Self::initial_slots_for(profile, &plan, &template)?;
        let (candidates, victims) = (reserve(EXPERTS)?, reserve(EXPERTS)?);
        let (ranked, pending) = (reserve(CELLS)?, reserve(ADAPT_SWAPS)?);
        let mut owner = Self {
            usage,
            resident,
            slots,
            candidates,
            victims,
            ranked,
            pending,
            rounds: 0,
            template,
            charged_bytes: plan.charged_bytes,
            metadata_bytes: 0,
        };
        owner.metadata_bytes = owner.measure_metadata()?;
        Ok(owner)
    }
    fn template_charges(template: &[[MoeWeightDescriptor; 3]; LAYERS]) -> Result<[[usize; 3]; LAYERS]> {
        let mut charges = [[0usize; 3]; LAYERS];
        for (layer, keys) in template.iter().enumerate() {
            if keys[0].layer as usize != layer || keys[0].expert != Some(0) {
                return Err(Error::IdentityMismatch);
            }
            blob_bytes(keys)?;
            charges[layer] = keys.map(|key| key.bytes);
        }
        Ok(charges)
    }
    fn initial_slots_for(
        profile: &RankedProfile,
        plan: &PrefixPlan,
        template: &[[MoeWeightDescriptor; 3]; LAYERS],
    ) -> Result<InitialSlots> {
        let mut usage = reserve(CELLS)?;
        usage.resize(CELLS, 0.0);
        let mut resident = reserve(CELLS)?;
        resident.resize(CELLS, -1);
        let mut slots = reserve(plan.prefix)?;
        for &(layer, expert) in &profile.ordered_pairs()[..plan.prefix] {
            let mut keys = template[usize::from(layer)];
            for key in &mut keys {
                key.expert = Some(u32::from(expert));
            }
            let bytes = blob_bytes(&keys)?;
            let index = cell(u32::from(layer), u32::from(expert))?;
            if resident[index] != -1 {
                return Err(Error::IdentityMismatch);
            }
            resident[index] = i32::try_from(slots.len()).map_err(|_| Error::Overflow)?;
            slots.push(Slot { keys, bytes });
        }
        Ok(InitialSlots { usage, resident, slots })
    }
    fn measure_metadata(&self) -> Result<usize> {
        let mut metadata = std::mem::size_of::<Self>();
        for bytes in [
            self.usage.capacity() * std::mem::size_of::<f32>(),
            self.resident.capacity() * std::mem::size_of::<i32>(),
            self.slots.capacity() * std::mem::size_of::<Slot>(),
            self.candidates.capacity() * std::mem::size_of::<(f32, u32)>(),
            self.victims.capacity() * std::mem::size_of::<(f32, u32)>(),
            self.ranked.capacity() * std::mem::size_of::<Swap>(),
            self.pending.capacity() * std::mem::size_of::<Swap>(),
        ] {
            metadata = metadata.checked_add(bytes).ok_or(Error::Overflow)?;
        }
        if metadata > HOST_CAP {
            return Err(Error::InputAllocation);
        }
        Ok(metadata)
    }
    pub(in super::super) fn metadata_bytes(&self) -> usize {
        self.metadata_bytes
    }
    pub(in super::super) fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
    pub(in super::super) fn initial_slots(&self) -> &[Slot] {
        &self.slots
    }
    pub(in super::super) fn resident_slot(&self, layer: u32, expert: u32) -> Result<Option<usize>> {
        let slot = self.resident[cell(layer, expert)?];
        if slot < 0 {
            return Ok(None);
        }
        let slot = slot as usize;
        let key = self.slots.get(slot).ok_or(Error::IdentityMismatch)?.keys[0];
        if key.layer != layer || key.expert != Some(expert) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Some(slot))
    }
    /// Exactly one increment per actual routed occurrence, including repeated
    /// expert IDs on different rows. No matrix-hit/miss or accepted-only proxy.
    pub(in super::super) fn observe(&mut self, layer: u32, experts: &[u32]) -> Result<()> {
        if experts.is_empty() || experts.len() > 640 {
            return Err(Error::InvalidDimension);
        }
        for &expert in experts {
            cell(layer, expert)?;
        }
        // Admission is atomic even near the floating-point domain boundary.
        for &expert in experts {
            if !(self.usage[cell(layer, expert)?] + experts.len() as f32).is_finite() {
                return Err(Error::NonFinite);
            }
        }
        for &expert in experts {
            self.usage[cell(layer, expert)?] += 1.0;
        }
        Ok(())
    }
    /// Called only after the actual verifier completed, before commit/draft,
    /// as generate.cpp does. Rounds persist across requests; model reset does
    /// not reset this immutable expert cache policy.
    pub(in super::super) fn completed_window(&mut self) -> Result<&[Swap]> {
        self.rounds = self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        self.ranked.clear();
        if !self.rounds.is_multiple_of(ADAPT_EVERY) || !self.pending.is_empty() {
            return Ok(&self.ranked);
        }
        for layer in 0..LAYERS {
            self.scan_layer(layer)?;
            self.rank_layer_swaps(layer)?;
        }
        self.ranked.sort_unstable_by(|a, b| b.gain.total_cmp(&a.gain));
        self.ranked.truncate(ADAPT_SWAPS);
        Ok(&self.ranked)
    }
    /// Splits one layer's experts into swap candidates (not resident, used twice or more) and victims.
    fn scan_layer(&mut self, layer: usize) -> Result<()> {
        self.candidates.clear();
        self.victims.clear();
        for expert in 0..EXPERTS {
            let index = layer * EXPERTS + expert;
            let value = self.usage[index];
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
            if self.resident[index] < 0 {
                if value >= 2.0 {
                    self.candidates.push((value, expert as u32));
                }
            } else {
                self.victims.push((value, expert as u32));
            }
        }
        Ok(())
    }
    fn rank_layer_swaps(&mut self, layer: usize) -> Result<()> {
        self.candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        self.victims.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for (&candidate, &victim) in self.candidates.iter().zip(&self.victims) {
            if candidate.0 < victim.0 + 1.5 {
                break;
            }
            let slot = self.resident[layer * EXPERTS + victim.1 as usize];
            if slot < 0 {
                return Err(Error::IdentityMismatch);
            }
            self.ranked.push(Swap {
                gain: candidate.0 - victim.0,
                layer: layer as u32,
                incoming: candidate.1,
                outgoing: victim.1,
                slot: slot as usize,
            });
        }
        Ok(())
    }
    pub(in super::super) fn incoming_keys(&self, swap: Swap) -> Result<[MoeWeightDescriptor; 3]> {
        self.validate_swap(swap)?;
        let mut keys = self.template[swap.layer as usize];
        for key in &mut keys {
            key.expert = Some(swap.incoming);
        }
        if blob_bytes(&keys)? != self.slots[swap.slot].bytes {
            return Err(Error::IdentityMismatch);
        }
        Ok(keys)
    }
    pub(super) fn validate_swap(&self, swap: Swap) -> Result<()> {
        if !swap.gain.is_finite()
            || swap.gain < 1.5
            || swap.incoming == swap.outgoing
            || self.resident_slot(swap.layer, swap.outgoing)? != Some(swap.slot)
            || self.resident_slot(swap.layer, swap.incoming)?.is_some()
            || !self.ranked.contains(&swap)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn validate_enqueue_batch(&self, swaps: &[Swap]) -> Result<()> {
        for (index, &swap) in swaps.iter().enumerate() {
            self.validate_swap(swap)?;
            if swaps[..index].iter().any(|s| swaps_conflict(s, &swap)) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    /// PRIVATE adapter seam, only after the real driver took ownership of the
    /// entire selected slot batch. Incoming and outgoing both CPU until genuine
    /// event completion. Not exposed as an external launch/ready certificate.
    pub(in super::super) fn mark_enqueued(&mut self, swaps: &[Swap]) -> Result<()> {
        if !self.pending.is_empty() || swaps.len() > ADAPT_SWAPS {
            return Err(Error::IdentityMismatch);
        }
        self.validate_enqueue_batch(swaps)?;
        for &swap in swaps {
            self.resident[cell(swap.layer, swap.outgoing)?] = -1;
            self.pending.push(swap);
        }
        // Source decays on a due scheduling round, including zero swaps. It
        // does not decay while the previous pending batch is still in flight.
        for value in &mut self.usage {
            *value *= 0.7;
        }
        Ok(())
    }
    /// Must be invoked ONLY by the owning adapter after consuming the opaque
    /// successful driver receipt. Metadata alone cannot certify event success.
    pub(in super::super) fn publish_completed(&mut self, index: usize) -> Result<()> {
        let swap = *self.pending.get(index).ok_or(Error::IdentityMismatch)?;
        if self.resident[cell(swap.layer, swap.incoming)?] != -1
            || self.resident[cell(swap.layer, swap.outgoing)?] != -1
            || self.slots[swap.slot].keys[0].expert != Some(swap.outgoing)
        {
            return Err(Error::IdentityMismatch);
        }
        let mut keys = self.template[swap.layer as usize];
        for key in &mut keys {
            key.expert = Some(swap.incoming);
        }
        self.slots[swap.slot].keys = keys;
        self.resident[cell(swap.layer, swap.incoming)?] = swap.slot as i32;
        self.pending.remove(index);
        Ok(())
    }
}
