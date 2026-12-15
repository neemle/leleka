//! Implements `OriginalFirstDraftEngine` for `OriginalServeEngine`: the first-draft stage of a round (seed, pick and
//! stage). Separate from `round_tally`, which counts the rounds.

use super::{
    DraftLimits, DraftPick, DraftStage, Error, FirstDraftSeed, FirstStage, OriginalFirstDraftEngine,
    OriginalServeEngine, OriginalServePort, Result,
};

/// Seed receipt for the CLI `draft_first` path; same one-shot caching.
impl<P: OriginalServePort> OriginalFirstDraftEngine<P::Seed> for OriginalServeEngine<P> {
    fn replay_first_seed_kv(&mut self, _seed: &P::Seed, t: usize, cell: i64, token: i32) -> Result<()> {
        self.usable()?;
        if t != self.max_t
            || cell < 0
            || token < 0
            || token as u32 >= self.vocabulary
            || self.commit_pending
            || !matches!(self.first, FirstStage::Idle)
            || !matches!(self.draft, DraftStage::Idle)
            || self.live_windows != 0
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn full_first_seed(&mut self, _seed: &P::Seed, cell: i64, token: i32, coupled: bool) -> Result<DraftPick> {
        self.usable()?;
        if !matches!(self.first, FirstStage::Idle) {
            return Err(Error::IdentityMismatch);
        }
        let first = FirstDraftSeed { seed: std::marker::PhantomData, cell, token };
        let limits = DraftLimits { max_drafts: self.max_drafts, min_p: self.min_p };
        let completion = self.port.draft_first(first, limits, coupled)?;
        completion.validate(self.vocabulary, self.max_drafts.max(1), cell, 0)?;
        let pick = self.cached_pick(&completion, 0);
        self.first = FirstStage::Seeded { completion, next: 1, cell };
        Ok(pick)
    }
    fn first_chain_step(&mut self, cell: i64, j: usize, previous_token: i32, _coupled: bool) -> Result<DraftPick> {
        self.usable()?;
        let FirstStage::Seeded { completion, next, cell: first } = &self.first else {
            return Err(Error::IdentityMismatch);
        };
        if j != *next
            || j >= completion.ids.len()
            || cell != first.checked_add(j as i64).ok_or(Error::Overflow)?
            || previous_token != completion.ids[j - 1]
        {
            return Err(Error::IdentityMismatch);
        }
        let pick = self.cached_pick(completion, j);
        if let FirstStage::Seeded { next, .. } = &mut self.first {
            *next += 1;
        }
        Ok(pick)
    }
    fn drain_first_seed(&mut self) -> Result<()> {
        let drained = self.port.drain_first();
        self.first = FirstStage::Idle;
        if drained.is_err() {
            self.poisoned = true;
        }
        drained
    }
}
