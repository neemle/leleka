//! Selection and publication of the verified prefix: rows are accepted while their tokens follow the greedy heads
//! from the seed (a rejected tail is dropped), and the matching journaled state is installed in the session and the
//! draft.

use super::{
    ChunkCommit, ChunkRowResidual, Error, LayerId, ModelBinding, Position, PrefixState, QwenChunkTxn,
    QwenSession, Rc, Result, STATE_CAPACITY, Stage, TargetStepProduct, TokenId, VerifiedDraftPublication,
    VerifiedTargetPrefix, greedy_prefix,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// The source step is the target step just before this chunk; returns the seed it predicted.
    fn verified_prefix_seed(&self, binding: &ModelBinding, source: &TargetStepProduct) -> Result<TokenId> {
        let (_, position, _, source_origin) = source.mtp_source(binding, self.session)?;
        if !self.session.binding.matches(&binding.identity())
            || !source_origin.same_prefix(&self.origin)
            || position.get().checked_add(1) != Some(self.start_position())
        {
            return Err(Error::IdentityMismatch);
        }
        source.predicted(self.session)
    }
    /// Every row is genuine and complete, including a rejected tail: its token and its head.
    fn verified_rows(&self, seed: TokenId) -> Result<([TokenId; 4], [TokenId; 4])> {
        let mut tokens = [seed; 4];
        let mut heads = [seed; 4];
        for index in 0..self.rows.len() {
            tokens[index] = self.rows[index].token;
            heads[index] = self.validate_verification_state(index)?.head.ok_or(Error::Unsupported(Stage::Output))?;
        }
        Ok((tokens, heads))
    }
    pub(in crate::qwen_forward) fn select_verified_prefix(
        &self,
        binding: &ModelBinding,
        source: &TargetStepProduct,
        eos: Option<TokenId>,
    ) -> Result<VerifiedTargetPrefix> {
        self.validate_publish()?;
        if !(1..=4).contains(&self.rows.len()) {
            return Err(Error::InvalidDimension);
        }
        let seed = self.verified_prefix_seed(binding, source)?;
        let (tokens, heads) = self.verified_rows(seed)?;
        let (count, expected) = greedy_prefix(seed, eos, &tokens[..self.rows.len()], &heads[..self.rows.len()])?;
        Ok(VerifiedTargetPrefix { chunk: self.chunk.clone(), origin: self.origin.clone(), count, next: expected })
    }

    /// The prefix does not come from this chunk and origin, or names an empty or too long prefix.
    fn prefix_mismatch(&self, prefix: &VerifiedTargetPrefix) -> bool {
        !Rc::ptr_eq(&prefix.chunk, &self.chunk)
            || !prefix.origin.same_prefix(&self.origin)
            || prefix.count == 0
            || prefix.count > self.rows.len()
    }
    pub(in crate::qwen_forward) fn validate_verified_prefix(&self, prefix: &VerifiedTargetPrefix) -> Result<()> {
        self.validate_publish()?;
        if self.prefix_mismatch(prefix) {
            return Err(Error::IdentityMismatch);
        }
        prefix.origin.validate(self.session)?;
        for index in 0..self.rows.len() {
            self.validate_verification_state(index)?.head.ok_or(Error::Unsupported(Stage::Output))?;
        }
        if self.validate_verification_state(prefix.count - 1)?.head != Some(prefix.next) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// With a device lease every GDN slot of the published state holds a prior valid at the end position.
    fn validate_lease_gdn(&self, state: &PrefixState, end: u64, leased: bool) -> Result<()> {
        if !leased {
            return Ok(());
        }
        let end_position = Position::new(end, self.session.binding.position_dimension())?;
        for slot in 0..STATE_CAPACITY {
            if self.session.gdn_layers[slot] {
                state.gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?.validate(
                    &self.session.binding,
                    &self.session.gdn_owner,
                    LayerId::new(slot as u64, self.session.binding.layer_dimension())?,
                    end_position,
                )?;
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn publish_verified_joint(
        mut self,
        prefix: VerifiedTargetPrefix,
        draft: impl VerifiedDraftPublication,
    ) -> Result<ChunkCommit> {
        self.validate_verified_prefix(&prefix)?;
        draft.validate(&self, &prefix)?;
        self.session.complete_cuda()?;
        let row = &self.rows[prefix.count - 1];
        let source = &self.witnesses[prefix.count - 1];
        let predecessors = [row.predecessors[1], i32::try_from(row.token.get()).map_err(|_| Error::InvalidToken)?];
        let end = row.position.get().checked_add(1).ok_or(Error::Overflow)?;
        let streams = copy_streams(source)?;
        let binding = source.binding.clone();
        let token = row.token;
        let position = row.position;
        let journal = self.verification.take().ok_or(Error::IdentityMismatch)?;
        let state = journal.states.into_iter().nth(prefix.count - 1).ok_or(Error::IdentityMismatch)?;
        self.validate_lease_gdn(&state, end, journal.device_lease.is_some())?;
        // All fallible work precedes either owner mutation. Rejected tail
        // states and row witnesses are dropped; no epoch or position rewind.
        install_prefix(self.session, state, predecessors, end);
        draft.publish();
        let origin = super::super::super::super::checkpoint::committed_origin(self.session);
        Ok(ChunkCommit { binding, token, position, output: Some(prefix.next), streams, origin })
    }
}

/// An owned copy of the witness residual streams.
fn copy_streams(source: &ChunkRowResidual) -> Result<Box<[f32]>> {
    let mut streams = Vec::new();
    streams.try_reserve_exact(source.streams.len()).map_err(|_| Error::InputAllocation)?;
    streams.extend_from_slice(source.streams.as_ref());
    Ok(streams.into_boxed_slice())
}
/// The infallible owner assignments of a verified publication.
fn install_prefix(session: &mut QwenSession<'_>, state: PrefixState, predecessors: [i32; 2], end: u64) {
    session.ple_state = state.ple;
    session.gdn_states = state.gdn;
    session.qsa_states = state.qsa;
    session.predecessors = predecessors;
    session.next_position = end;
}
