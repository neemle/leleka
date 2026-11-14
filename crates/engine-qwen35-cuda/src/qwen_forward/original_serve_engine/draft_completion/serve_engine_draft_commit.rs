//! OriginalServeEngine: constructor, window admission and checks, and the one-shot MTP draft (replay, seed, chain)
//! cached for the controller's callbacks, with commit enqueued before any draft reads the branch.
//! The engine only keeps the protocol discipline; every number comes from the `OriginalServePort` owners behind it.

use super::{
    CommittedWindow, DraftCompletion, DraftLimits, DraftPick, DraftStage, Error, FirstStage, MAX_T,
    OriginalDraftEngine, OriginalServeEngine, OriginalServePort, Rc, Result, ServedWindow, TargetSeedRow,
};

impl DraftCompletion {
    pub(in super::super) fn validate(&self, vocabulary: u32, max_picks: usize, cell: i64, row: usize) -> Result<()> {
        let n = self.ids.len();
        if n == 0
            || n > max_picks
            || n != self.probabilities.len()
            || self.first_cell != cell
            || self.accepted_row != row
        {
            return Err(Error::IdentityMismatch);
        }
        if self.ids.iter().any(|&v| v < 0 || v as u32 >= vocabulary) {
            return Err(Error::InvalidToken);
        }
        if self.probabilities.iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p)) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
}
impl<W> ServedWindow<W> {
    pub(crate) fn rows(&self) -> usize {
        self.t
    }
    pub(crate) fn committed_rows(&self) -> Option<usize> {
        self.committed
    }
}
impl<P: OriginalServePort> OriginalServeEngine<P> {
    pub(crate) fn new(port: P, vocabulary: u32, max_t: usize, max_drafts: usize) -> Result<Self> {
        if vocabulary == 0 || vocabulary > 262144 || !(1..=MAX_T).contains(&max_t) || max_drafts > max_t - 1 {
            return Err(Error::InvalidDimension);
        }
        Ok(Self {
            port,
            owner: Rc::new(()),
            vocabulary,
            max_t,
            max_drafts,
            min_p: 0.0,
            plan_drafts: max_drafts,
            serial: 0,
            live_windows: 0,
            commit_pending: false,
            adaptive_pending: false,
            history_staged: None,
            draft: DraftStage::Idle,
            first: FirstStage::Idle,
            poisoned: false,
        })
    }
    /// The request's draft confidence floor; the controller uses the same value
    /// when it stops the chain, and `drain_draft` cross-checks the two.
    pub(crate) fn set_min_p(&mut self, min_p: f32) -> Result<()> {
        if !min_p.is_finite() || min_p < 0.0 {
            return Err(Error::InvalidDimension);
        }
        if self.live_windows != 0 || self.commit_pending {
            return Err(Error::IdentityMismatch);
        }
        self.min_p = min_p;
        Ok(())
    }
    pub(crate) fn port(&self) -> &P {
        &self.port
    }
    pub(crate) fn port_mut(&mut self) -> &mut P {
        &mut self.port
    }
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    pub(crate) fn commit_pending(&self) -> bool {
        self.commit_pending
    }
    pub(crate) fn into_port(self) -> P {
        self.port
    }
    pub(in super::super) fn usable(&self) -> Result<()> {
        if self.poisoned { Err(Error::IdentityMismatch) } else { Ok(()) }
    }
    pub(in super::super) fn window_ok(&self, w: &ServedWindow<P::Window>) -> Result<()> {
        if !Rc::ptr_eq(&self.owner, &w.owner) || w.serial != self.serial {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Session reads (checkpoint, validate) require the previous commit's event.
    pub(in super::super) fn settle_commit(&mut self) -> Result<()> {
        if self.commit_pending {
            self.commit_pending = false;
            if let Err(e) = self.port.wait_commit() {
                self.poisoned = true;
                return Err(e);
            }
        }
        Ok(())
    }
    pub(in super::super) fn admit_verify(&self, inputs: &[i32], consumed: &[i32]) -> Result<()> {
        if inputs.is_empty()
            || inputs.len() > self.max_t
            || self.live_windows != 0
            || self.commit_pending
            || !matches!(self.draft, DraftStage::Idle)
        {
            return Err(Error::IdentityMismatch);
        }
        if inputs.iter().chain(consumed).any(|&v| v < 0 || v as u32 >= self.vocabulary) {
            return Err(Error::InvalidToken);
        }
        Ok(())
    }
    pub(in super::super) fn checked_outputs(
        &self,
        window: &P::Window,
        position: i64,
        inputs: &[i32],
    ) -> Result<[i32; MAX_T]> {
        let t = inputs.len();
        self.port.validate_window(window, position, inputs)?;
        let out = self.port.window_outputs(window);
        if out.len() != t {
            return Err(Error::IdentityMismatch);
        }
        let mut copy = [0; MAX_T];
        copy[..t].copy_from_slice(out);
        Ok(copy)
    }
    pub(in super::super) fn register_window(
        &mut self,
        window: P::Window,
        position: i64,
        inputs: &[i32],
        outputs: [i32; MAX_T],
    ) -> Result<ServedWindow<P::Window>> {
        self.serial = self.serial.checked_add(1).ok_or(Error::Overflow)?;
        self.live_windows += 1;
        self.history_staged = None;
        let t = inputs.len();
        let mut copy_in = [0; MAX_T];
        copy_in[..t].copy_from_slice(inputs);
        Ok(ServedWindow {
            window,
            owner: Rc::clone(&self.owner),
            serial: self.serial,
            position,
            inputs: copy_in,
            outputs,
            t,
            committed: None,
        })
    }
    pub(in super::super) fn admit_seed(
        &self,
        verified: &ServedWindow<P::Window>,
        row: usize,
        cell: i64,
        token: i32,
    ) -> Result<()> {
        let keep = verified.committed.ok_or(Error::IdentityMismatch)?;
        match self.draft {
            DraftStage::Replayed { serial } if serial == verified.serial => {}
            _ => return Err(Error::IdentityMismatch),
        }
        if row + 1 != keep
            || row >= verified.t
            || cell != verified.position.checked_add(row as i64).ok_or(Error::Overflow)?
            || token != verified.outputs[row]
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn after_restore(&mut self) {
        self.draft = DraftStage::Idle;
        self.first = FirstStage::Idle;
        self.history_staged = None;
    }
    pub(in super::super) fn cached_pick(&self, completion: &DraftCompletion, index: usize) -> DraftPick {
        DraftPick { token: completion.ids[index], probability: completion.probabilities[index] }
    }
}

impl<P: OriginalServePort> OriginalDraftEngine<ServedWindow<P::Window>> for OriginalServeEngine<P> {
    fn replay_target_kv(&mut self, verified: &ServedWindow<P::Window>, p: i64, outputs: &[i32]) -> Result<()> {
        self.usable()?;
        self.window_ok(verified)?;
        // Literal order: commit is enqueued BEFORE any draft reads the branch.
        if verified.committed.is_none()
            || !matches!(self.draft, DraftStage::Idle)
            || p != verified.position
            || outputs != &verified.outputs[..verified.t]
        {
            return Err(Error::IdentityMismatch);
        }
        self.draft = DraftStage::Replayed { serial: verified.serial };
        Ok(())
    }
    fn full_target_seed(
        &mut self,
        verified: &ServedWindow<P::Window>,
        seed: TargetSeedRow,
        coupled: bool,
    ) -> Result<DraftPick> {
        let TargetSeedRow { row, cell, token } = seed;
        self.usable()?;
        self.window_ok(verified)?;
        self.admit_seed(verified, row, cell, token)?;
        // A coupled draft is sampled with the staged history of THIS window.
        if coupled && self.history_staged != Some(verified.serial) {
            return Err(Error::IdentityMismatch);
        }
        let max_picks = self.plan_drafts.max(1);
        let committed = CommittedWindow {
            window: &verified.window,
            position: verified.position,
            accepted_row: row,
            outputs: &verified.outputs[..verified.t],
        };
        let limits = DraftLimits { max_drafts: self.plan_drafts, min_p: self.min_p };
        let completion = self.port.draft_committed(committed, limits, coupled)?;
        completion.validate(self.vocabulary, max_picks, cell, row)?;
        let pick = self.cached_pick(&completion, 0);
        self.draft = DraftStage::Seeded { completion, next: 1 };
        Ok(pick)
    }
    fn full_chain_step(&mut self, cell: i64, j: usize, previous_token: i32, _coupled: bool) -> Result<DraftPick> {
        self.usable()?;
        let DraftStage::Seeded { completion, next } = &self.draft else { return Err(Error::IdentityMismatch) };
        if j != *next
            || j >= completion.ids.len()
            || cell != completion.first_cell.checked_add(j as i64).ok_or(Error::Overflow)?
            || previous_token != completion.ids[j - 1]
        {
            return Err(Error::IdentityMismatch);
        }
        let pick = self.cached_pick(completion, j);
        if let DraftStage::Seeded { next, .. } = &mut self.draft {
            *next += 1;
        }
        Ok(pick)
    }
    fn stage_coupled_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        self.usable()?;
        if next < 0 || next as u32 >= self.vocabulary || consumed.iter().any(|&v| v < 0 || v as u32 >= self.vocabulary)
        {
            return Err(Error::InvalidToken);
        }
        self.port.stage_draft_history(consumed, next)?;
        // The sampled history belongs to the window just verified (serial stays
        // valid until the next verify bumps it).
        self.history_staged = Some(self.serial);
        Ok(())
    }
    fn set_draft_plan(&mut self, max_drafts: usize, min_p: f32) -> Result<()> {
        self.usable()?;
        if max_drafts == 0 || max_drafts > self.max_drafts || !min_p.is_finite() || min_p < 0.0 {
            return Err(Error::InvalidDimension);
        }
        if !matches!(self.draft, DraftStage::Idle) {
            return Err(Error::IdentityMismatch);
        }
        self.plan_drafts = max_drafts;
        self.min_p = min_p;
        Ok(())
    }
    fn drain_draft(&mut self) -> Result<()> {
        // Always drain the real owner; then cross-check the controller's chain
        // length against the one-shot completion.
        let drained = self.port.drain_draft();
        let stage = std::mem::replace(&mut self.draft, DraftStage::Idle);
        if drained.is_err() {
            self.poisoned = true;
        }
        drained?;
        if let DraftStage::Seeded { completion, next } = stage {
            let n = completion.ids.len();
            if next < n {
                // The controller stopped early: only legal when the literal stop
                // rule fires (confidence below the floor or the draft cap).
                let stopped =
                    completion.probabilities[next - 1] < self.min_p || next >= self.plan_drafts.min(self.max_t - 1);
                if !stopped {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        Ok(())
    }
}
