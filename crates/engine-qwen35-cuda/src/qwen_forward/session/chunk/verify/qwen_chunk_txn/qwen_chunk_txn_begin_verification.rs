//! Start of a verification window: validates the source target step, preflights the host charge and the device GDN
//! workspace, records the device GDN proofs and replays them into the canonical prior; also the layer-one PLE row
//! checks.

use super::{
    Error, GdnChunkAnchor, GdnChunkJournal, GdnPrior, HOST_LIMIT, LayerId, ModelBinding, Position, PrefixState,
    QwenChunkTxn, QwenSession, Rc, Result, Row, STATE_CAPACITY, Stage, TargetStepProduct, TokenId, TokenLayer,
    VerificationJournal, VerifiedTargetPrefix, host_charge_bounded, verification_extra_charge,
};
use leleka_cuda_driver::Dims;

/// The device lease and the verification workspace a replay runs on.
type ReplayInputs<'ctx> = (
    Rc<crate::qwen_forward::gdn::verification::ActiveLease>,
    Rc<std::cell::RefCell<crate::qwen_forward::gdn::verification::Workspace<'ctx>>>,
);

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn validate_verification_source(
        binding: &ModelBinding,
        source: &TargetStepProduct,
        eos: Option<TokenId>,
        session: &QwenSession<'driver>,
    ) -> Result<TokenId> {
        let (_, position, _, _) = source.mtp_source(binding, session)?;
        let seed = source.predicted(session)?;
        if !session.binding.matches(&binding.identity())
            || position.get().checked_add(1) != Some(session.next_position)
            || Some(seed) == eos
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(seed)
    }

    pub(in crate::qwen_forward) fn preflight_mtp_verification(
        session: &QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: usize,
        host_remaining: usize,
    ) -> Result<()> {
        session.target_origin()?;
        if !session.binding.matches(&binding.identity()) || session.layer_count != binding.layer_count() {
            return Err(Error::IdentityMismatch);
        }
        let end = session.next_position.checked_add(tokens as u64).ok_or(Error::Overflow)?;
        let cells = binding.input_constants().bound_cells();
        let total = verification_total_charge(binding.dims(), tokens, end, cells)?;
        if end >= u64::from(binding.input_constants().serving_context_cells()) {
            return Err(Error::InvalidPosition);
        }
        if total > host_remaining.min(HOST_LIMIT) {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    pub(in crate::qwen_forward) fn begin_mtp_verification(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        host_remaining: usize,
    ) -> Result<Self> {
        Self::preflight_mtp_verification(session, binding, tokens.len(), host_remaining)?;
        let end = session.next_position.checked_add(tokens.len() as u64).ok_or(Error::Overflow)?;
        let cells = binding.input_constants().bound_cells();
        let extra = verification_extra_charge(binding.dims(), tokens.len(), end, cells)?;
        let available = host_remaining.min(HOST_LIMIT).checked_sub(extra).ok_or(Error::InputAllocation)?;
        // Both charges are admitted before rows, pointer journals or numeric
        // producers allocate. This preserves the old admission and VRAM cap.
        let mut txn = Self::begin_windowed256(session, binding, tokens, None, available)?;
        let mut states = Vec::new();
        states.try_reserve_exact(tokens.len()).map_err(|_| Error::InputAllocation)?;
        states.resize_with(tokens.len(), || PrefixState {
            ple: None,
            gdn: std::array::from_fn(|_| None),
            device_gdn: std::array::from_fn(|_| None),
            qsa: std::array::from_fn(|_| None),
            head: None,
        });
        txn.verification = Some(VerificationJournal { states, device_lease: None });
        Ok(txn)
    }

    /// The host charge of the rows plus the device-GDN metadata must fit what remains of the verification cap.
    fn admit_verification_charge(&self, metadata: usize, host_remaining: usize) -> Result<()> {
        let serving_cells = self.session.binding.bound_cells();
        let dims = self.session.binding.dims();
        let charged = host_charge_bounded(dims, self.rows.len(), self.end, (256, serving_cells))?
            .checked_add(verification_extra_charge(dims, self.rows.len(), self.end, serving_cells)?)
            .and_then(|n| n.checked_add(metadata))
            .ok_or(Error::Overflow)?;
        if charged > host_remaining.min(HOST_LIMIT) {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    /// The device-GDN verification workspace of the cache, with its metadata admitted under the host cap.
    fn admit_device_gdn<'ctx>(
        &self,
        binding: &ModelBinding,
        cache: &crate::qwen_forward::dense_weight_cache::DenseWeightCache<'ctx>,
        host_remaining: usize,
    ) -> Result<Option<Rc<std::cell::RefCell<crate::qwen_forward::gdn::verification::Workspace<'ctx>>>>> {
        self.check()?;
        self.origin.validate(self.session)?;
        let context = self.session.mtp_context()?;
        let Some(workspace) = cache.gdn_verification_workspace(binding, context)? else {
            return Ok(None);
        };
        let metadata = workspace.try_borrow().map_err(|_| Error::IdentityMismatch)?.metadata_bytes()?;
        self.admit_verification_charge(metadata, host_remaining)?;
        Ok(Some(workspace))
    }
    pub(in crate::qwen_forward) fn enable_device_gdn_verification(
        &mut self,
        binding: &ModelBinding,
        cache: &crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,
        host_remaining: usize,
    ) -> Result<()> {
        let Some(workspace) = self.admit_device_gdn(binding, cache, host_remaining)? else {
            return Ok(());
        };
        let window_off = self.rows.len() > 3 || self.next_layer != 0 || self.next_row != 0;
        let journal = self.verification.as_mut().ok_or(Error::IdentityMismatch)?;
        if journal.device_lease.is_some() || window_off {
            return Err(Error::IdentityMismatch);
        }
        let lease = workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.begin(
            &self.session.binding,
            &self.origin,
            &self.chunk,
            self.rows.len(),
        )?;
        journal.device_lease = Some(lease);
        Ok(())
    }
    pub(in crate::qwen_forward) fn device_gdn_lease(
        &self,
    ) -> Result<Option<Rc<crate::qwen_forward::gdn::verification::ActiveLease>>> {
        let lease = self.verification.as_ref().and_then(|j| j.device_lease.as_ref());
        if lease.is_none() {
            return Ok(None);
        }
        self.check()?;
        self.origin.validate(self.session)?;
        if let Some(lease) = lease {
            lease.validate(&self.session.binding, &self.origin, &self.chunk, self.rows.len())?;
        }
        Ok(lease.cloned())
    }
    pub(in super::super::super) fn record_device_gdn(
        &mut self,
        index: usize,
        layer: LayerId,
        proof: Rc<crate::qwen_forward::gdn::verification::VerifiedRow>,
    ) -> Result<()> {
        let lease = self.device_gdn_lease()?.ok_or(Error::IdentityMismatch)?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        proof.validate(&lease, layer, index, TokenLayer::new(row.token, row.position, layer))?;
        let state = self
            .verification
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .states
            .get_mut(index)
            .ok_or(Error::IdentityMismatch)?;
        if state.gdn[layer.get() as usize].is_some() || state.device_gdn[layer.get() as usize].is_some() {
            return Err(Error::IdentityMismatch);
        }
        state.device_gdn[layer.get() as usize] = Some(proof);
        Ok(())
    }
    /// The device proofs of the first `count` rows for GDN layer `layer`, each validated against its row.
    fn slot_proofs(
        &self,
        slot: usize,
        layer: LayerId,
        lease: &Rc<crate::qwen_forward::gdn::verification::ActiveLease>,
        count: usize,
    ) -> Result<Vec<Rc<crate::qwen_forward::gdn::verification::VerifiedRow>>> {
        let mut proofs = Vec::new();
        proofs.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        for index in 0..count {
            let state = self.validate_verification_state(index)?;
            let proof = state.device_gdn[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            let actual = &self.rows[index];
            proof.validate(lease, layer, index, TokenLayer::new(actual.token, actual.position, layer))?;
            proofs.push(proof.clone());
        }
        Ok(proofs)
    }
    /// Replay one GDN layer's device proofs into the canonical prior at the end of the first `count` rows.
    fn replay_slot(
        &self,
        slot: usize,
        count: usize,
        (lease, workspace): (
            &Rc<crate::qwen_forward::gdn::verification::ActiveLease>,
            &std::cell::RefCell<crate::qwen_forward::gdn::verification::Workspace<'_>>,
        ),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<GdnPrior> {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.origin.validate(self.session)?;
        let layer = LayerId::new(slot as u64, self.session.binding.layer_dimension())?;
        let proofs = self.slot_proofs(slot, layer, lease, count)?;
        let prior =
            workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.replay(lease, &proofs, cancelled)?;
        self.validate_replayed_prior(&prior, layer, count)?;
        Ok(prior)
    }
    /// The replayed prior stands at the end of the first `count` rows.
    fn validate_replayed_prior(&self, prior: &GdnPrior, layer: LayerId, count: usize) -> Result<()> {
        let end = self.start_position().checked_add(count as u64).ok_or(Error::Overflow)?;
        let end = Position::new(end, self.session.binding.position_dimension())?;
        prior.validate(&self.session.binding, &self.session.gdn_owner, layer, end)
    }
    /// Replay every GDN layer's device proofs; the other slots stay empty.
    fn replay_all_slots(
        &self,
        count: usize,
        (lease, workspace): (
            &Rc<crate::qwen_forward::gdn::verification::ActiveLease>,
            &std::cell::RefCell<crate::qwen_forward::gdn::verification::Workspace<'_>>,
        ),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<[Option<GdnPrior>; STATE_CAPACITY]> {
        let mut sealed = std::array::from_fn(|_| None);
        for (slot, output) in sealed.iter_mut().enumerate() {
            if !self.session.gdn_layers[slot] {
                continue;
            }
            *output = Some(self.replay_slot(slot, count, (lease, workspace), cancelled)?);
        }
        Ok(sealed)
    }
    /// The live device lease and the verification workspace, for a replay of the first `count` rows.
    fn replay_inputs<'ctx>(
        &self,
        binding: &ModelBinding,
        cache: &crate::qwen_forward::dense_weight_cache::DenseWeightCache<'ctx>,
        count: usize,
    ) -> Result<ReplayInputs<'ctx>> {
        let lease = self.device_gdn_lease()?.ok_or(Error::IdentityMismatch)?;
        if count == 0 || count > self.rows.len() {
            return Err(Error::IdentityMismatch);
        }
        let workspace =
            cache.gdn_verification_workspace(binding, self.session.mtp_context()?)?.ok_or(Error::IdentityMismatch)?;
        Ok((lease, workspace))
    }
    pub(in super::super) fn replay_device_prefix(
        &self,
        binding: &ModelBinding,
        cache: &crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,
        count: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<[Option<GdnPrior>; STATE_CAPACITY]> {
        let (lease, workspace) = self.replay_inputs(binding, cache, count)?;
        let sealed = self.replay_all_slots(count, (&lease, &workspace), &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.origin.validate(self.session)?;
        Ok(sealed)
    }
    pub(in crate::qwen_forward) fn seal_device_gdn_prefix(
        &mut self,
        binding: &ModelBinding,
        cache: &crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,
        prefix: &VerifiedTargetPrefix,
        cancelled: impl FnMut() -> bool,
    ) -> Result<()> {
        self.validate_verified_prefix(prefix)?;
        if self.device_gdn_lease()?.is_none() {
            return Ok(());
        }
        // Stage ALL36 actual replayed canonical priors before either owner mutation.
        let sealed = self.replay_device_prefix(binding, cache, prefix.count, cancelled)?;
        self.verification.as_mut().ok_or(Error::IdentityMismatch)?.states[prefix.count - 1].gdn = sealed;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn materialize_device_gdn_observer(
        &mut self,
        binding: &ModelBinding,
        cache: &crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<()> {
        if self.device_gdn_lease()?.is_none() || !crate::qwen_forward::mtp_decode::batch_gpu::collecting() {
            return Ok(());
        }
        for count in 1..=self.rows.len() {
            let sealed = self.replay_device_prefix(binding, cache, count, &mut cancelled)?;
            self.verification.as_mut().ok_or(Error::IdentityMismatch)?.states[count - 1].gdn = sealed;
        }
        Ok(())
    }
    pub(in super::super) fn verification_row_position(&self, index: usize, position: Position) -> Result<Position> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        if row.position != position || self.gdn_chunk.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Position::new(position.get().checked_add(1).ok_or(Error::Overflow)?, self.session.binding.position_dimension())
    }
    /// The chunk is the layer-one GDN chunk of this transaction, with the same extent and first row.
    fn ple_chunk_extent(&self, start: &GdnChunkAnchor) -> bool {
        Rc::ptr_eq(&start.chunk, &self.chunk)
            && start.layer.get() == 1
            && self.next_layer == 1
            && start.count == self.rows.len()
            && start.end == self.end
            && self.rows.first().is_some_and(|row| row.position == start.first)
    }
    /// The row sits at `position` inside the phase window and has completed layer zero only.
    fn ple_row_matches(
        start: &GdnChunkAnchor,
        row: &Row,
        (index, position): (usize, Position),
        (first, end): (usize, usize),
    ) -> bool {
        start.first.get().checked_add(index as u64) == Some(position.get())
            && row.position == position
            && row.completed == 1
            && index >= first
            && index < end
    }
    /// The cursors and the journal stand at the first row of the window, with no batch or authorisation open.
    fn ple_cursors_at(&self, journal: &GdnChunkJournal, (first, index): (usize, usize)) -> bool {
        self.next_row == first
            && self.attention.layer == Some(journal.start.0.layer)
            && self.attention.next == index
            && self.batch.layer.is_none()
            && self.attention.authorized.is_none()
            && journal.accepted == first
    }
    /// The row is the next PLE row of the layer-one GDN chunk: same chunk, extent and position, none ahead of it.
    fn ple_row_in_chunk(
        &self,
        journal: &GdnChunkJournal,
        row: &Row,
        (index, position): (usize, Position),
        (first, end): (usize, usize),
    ) -> bool {
        let start = &journal.start.0;
        self.ple_chunk_extent(start)
            && Self::ple_row_matches(start, row, (index, position), (first, end))
            && self.ple_cursors_at(journal, (first, index))
    }
    // PLE completes before this layer's GDN recurrence consumes its rows.
    // Its genuine next prior may be journaled without claiming a GDN prior.
    pub(in super::super) fn verification_ple_row_position(&self, index: usize, position: Position) -> Result<Position> {
        let Some(journal) = self.gdn_chunk.as_ref() else {
            return self.verification_row_position(index, position);
        };
        let (first, end) = self.phase_span()?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let start = &journal.start.0;
        journal.start.validate_binding(&self.session.binding)?;
        if !self.ple_row_in_chunk(journal, row, (index, position), (first, end)) {
            return Err(Error::IdentityMismatch);
        }
        start.prior.validate(&self.session.binding, &self.session.gdn_owner, start.layer, start.first)?;
        Position::new(position.get().checked_add(1).ok_or(Error::Overflow)?, self.session.binding.position_dimension())
    }
    pub(in super::super::super) fn record_verification_ple(&mut self, index: usize, position: Position) -> Result<()> {
        if self.verification.is_none() {
            return Ok(());
        }
        let end = self.verification_ple_row_position(index, position)?;
        let prior = self.next_ple.as_ref().ok_or(Error::Unsupported(Stage::Input))?;
        prior.validate(&self.session.binding, &self.session.ple_owner, end)?;
        let journal = self.verification.as_mut().ok_or(Error::IdentityMismatch)?;
        let state = journal.states.get_mut(index).ok_or(Error::IdentityMismatch)?;
        if state.ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        state.ple = Some(prior.clone());
        Ok(())
    }
}

/// The host charge of `tokens` rows ending at `end` plus the verification extra charge.
fn verification_total_charge(dims: Dims, tokens: usize, end: u64, serving_cells: u64) -> Result<usize> {
    let extra = verification_extra_charge(dims, tokens, end, serving_cells)?;
    host_charge_bounded(dims, tokens, end, (256, serving_cells))?.checked_add(extra).ok_or(Error::Overflow)
}
