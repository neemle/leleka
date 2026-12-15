//! The host's own bookkeeping of one request's committed lineage, free of every device owner.
//!
//! The serve controller reasons about `consumed` (the tokens the session holds), the current input and
//! the position. The session, the verifier and the draft ring are the authorities, but the host also
//! keeps the committed token sequence: it is the penalty-history tail of the next window, the
//! coupled-draft history, and the evidence that the controller and the session agree. This ledger is that
//! sequence plus the window state machine (`Idle -> Open -> Idle`) that decides when a restore must repair
//! a physical owner. It mints nothing and certifies no numerics.
use super::contract::{Error, Result};
use super::token_memo::PrefixMemo;
use std::cell::Cell;

const VOCABULARY: i32 = 248_320;

/// What the controller may ask a host to undo after `checkpoint`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct LedgerCheckpoint {
    pub(in crate::qwen_forward) committed_len: usize,
    pub(in crate::qwen_forward) position: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Window {
    Idle,
    /// `run` started at `position` with `rows` inputs; nothing is published yet.
    Open {
        position: u64,
        rows: usize,
    },
    /// `commit` was enqueued for `keep` rows; the session is published when the event completes.
    Committing {
        position: u64,
        rows: usize,
        keep: usize,
    },
}

pub(in crate::qwen_forward) struct ServeLedger {
    committed: Vec<i32>,
    limit: u64,
    window: Window,
    /// A window ran and its physical effects (provisional QSA appends, an armed journal) were never
    /// published; the owners must be rolled back to the session's lineage before they are reused.
    dirty: bool,
    failed: bool,
    /// What `agrees_with` already compared: the controller's `consumed` and `committed` only grow, so each round
    /// compares the tokens
    /// appended since the last one (a full pass every `token_memo::FULL_EVERY` rounds) instead of both whole histories.
    agreed: Cell<PrefixMemo>,
}

impl ServeLedger {
    /// `limit` is the last position a state may end at (the context bound).
    pub(in crate::qwen_forward) fn new(committed: Vec<i32>, limit: u64) -> Result<Self> {
        if committed.iter().any(|&t| !(0..VOCABULARY).contains(&t)) {
            return Err(Error::InvalidToken);
        }
        if committed.len() as u64 > limit {
            return Err(Error::InvalidPosition);
        }
        Ok(Self {
            committed,
            limit,
            window: Window::Idle,
            dirty: false,
            failed: false,
            agreed: Cell::new(PrefixMemo::new()),
        })
    }
    /// `committed == consumed`, examining only the tokens appended since the last successful comparison of the same
    /// buffer.
    pub(in crate::qwen_forward) fn agrees_with(&self, consumed: &[i32]) -> bool {
        let mut memo = self.agreed.get();
        let equal = memo.equal(consumed, &self.committed);
        self.agreed.set(memo);
        equal
    }
    pub(in crate::qwen_forward) fn committed(&self) -> &[i32] {
        &self.committed
    }
    pub(in crate::qwen_forward) fn limit(&self) -> u64 {
        self.limit
    }
    pub(in crate::qwen_forward) fn is_dirty(&self) -> bool {
        self.dirty
    }
    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed
    }
    #[cfg(test)]
    pub(in crate::qwen_forward) fn poison(&mut self) {
        self.failed = true;
    }
    fn live(&self) -> Result<()> {
        if self.failed { Err(Error::IdentityMismatch) } else { Ok(()) }
    }

    /// The controller's view must be the session's: `consumed` is exactly the committed sequence, the
    /// position is its length and the session's next position.
    pub(in crate::qwen_forward) fn validate_current(
        &self,
        consumed: &[i32],
        input: i32,
        position: i64,
        session_position: u64,
    ) -> Result<()> {
        self.live()?;
        if !(0..VOCABULARY).contains(&input) {
            return Err(Error::InvalidToken);
        }
        let position = u64::try_from(position).map_err(|_| Error::InvalidPosition)?;
        if position != session_position
            || consumed.len() as u64 != position
            || !self.agrees_with(consumed)
            || !matches!(self.window, Window::Idle)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in crate::qwen_forward) fn checkpoint(&self, session_position: u64) -> Result<LedgerCheckpoint> {
        self.live()?;
        if !matches!(self.window, Window::Idle) || self.committed.len() as u64 != session_position {
            return Err(Error::IdentityMismatch);
        }
        Ok(LedgerCheckpoint { committed_len: self.committed.len(), position: session_position })
    }

    /// A verification window is about to run. The penalty tail is `consumed`; the window starts at the
    /// session's position and ends inside the context.
    pub(in crate::qwen_forward) fn begin_window(
        &mut self,
        position: i64,
        inputs: &[i32],
        consumed: &[i32],
        session_position: u64,
    ) -> Result<()> {
        self.validate_current(consumed, *inputs.first().ok_or(Error::InvalidDimension)?, position, session_position)?;
        if inputs.len() > 8 {
            return Err(Error::InvalidDimension);
        }
        if inputs.iter().any(|&t| !(0..VOCABULARY).contains(&t)) {
            return Err(Error::InvalidToken);
        }
        let end = session_position.checked_add(inputs.len() as u64).ok_or(Error::Overflow)?;
        if end > self.limit {
            return Err(Error::InvalidPosition);
        }
        self.window = Window::Open { position: session_position, rows: inputs.len() };
        // From the first launch on, the journal and the provisional appends are live.
        self.dirty = true;
        Ok(())
    }

    /// `commit(keep)` was enqueued for the open window.
    pub(in crate::qwen_forward) fn commit_enqueued(&mut self, keep: usize) -> Result<()> {
        self.live()?;
        match self.window {
            Window::Open { position, rows } if (1..=rows).contains(&keep) => {
                self.window = Window::Committing { position, rows, keep };
                Ok(())
            }
            _ => Err(Error::IdentityMismatch),
        }
    }

    /// The commit event completed and the session published `accepted` (the committed INPUT tokens).
    /// Only the exact prefix the enqueue named may be appended.
    pub(in crate::qwen_forward) fn published(&mut self, position: i64, accepted: &[i32]) -> Result<()> {
        self.live()?;
        match self.window {
            Window::Committing { position: at, keep, .. }
                if u64::try_from(position).ok() == Some(at) && accepted.len() == keep =>
            {
                if accepted.iter().any(|&t| !(0..VOCABULARY).contains(&t)) {
                    return Err(Error::InvalidToken);
                }
                if self.committed.len() as u64 != at {
                    return Err(Error::IdentityMismatch);
                }
                self.committed.try_reserve(accepted.len()).map_err(|_| Error::InputAllocation)?;
                self.committed.extend_from_slice(accepted);
                self.window = Window::Idle;
                self.dirty = false;
                Ok(())
            }
            _ => Err(Error::IdentityMismatch),
        }
    }

    /// The controller asked to undo back to `checkpoint`. Possible only while the session never advanced
    /// past it (a window that did not publish); the owners are then repaired by the host at the end of
    /// the decode. A publication in between cannot be undone and poisons the ledger.
    pub(in crate::qwen_forward) fn restore(
        &mut self,
        checkpoint: &LedgerCheckpoint,
        session_position: u64,
    ) -> Result<()> {
        if session_position != checkpoint.position
            || self.committed.len() != checkpoint.committed_len
            || matches!(self.window, Window::Committing { .. })
        {
            // An enqueued commit may already have changed the verifier's canonical state.
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        self.window = Window::Idle;
        // `dirty` is left as is: an opened window still needs its physical rollback.
        Ok(())
    }

    /// After the decode phase ended and the owners were rolled back to the session's lineage.
    #[cfg(test)]
    pub(in crate::qwen_forward) fn repaired(&mut self) {
        self.window = Window::Idle;
        self.dirty = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(prompt: &[i32]) -> ServeLedger {
        ServeLedger::new(prompt.to_vec(), 100).unwrap()
    }

    #[test]
    fn committed_prefix_is_validated_against_the_controller_view() {
        let l = ledger(&[5, 6, 7]);
        assert!(l.validate_current(&[5, 6, 7], 8, 3, 3).is_ok());
        assert_eq!(l.validate_current(&[5, 6], 8, 3, 3), Err(Error::IdentityMismatch));
        assert_eq!(l.validate_current(&[5, 6, 9], 8, 3, 3), Err(Error::IdentityMismatch));
        assert_eq!(l.validate_current(&[5, 6, 7], 8, 4, 4), Err(Error::IdentityMismatch));
        assert_eq!(l.validate_current(&[5, 6, 7], 8, 3, 2), Err(Error::IdentityMismatch));
        assert_eq!(l.validate_current(&[5, 6, 7], 8, -1, 3), Err(Error::InvalidPosition));
        assert_eq!(l.validate_current(&[5, 6, 7], 248_320, 3, 3), Err(Error::InvalidToken));
        assert_eq!(ServeLedger::new(vec![-1], 10).err(), Some(Error::InvalidToken));
        assert_eq!(ServeLedger::new(vec![1; 11], 10).err(), Some(Error::InvalidPosition));
    }

    #[test]
    fn the_comparison_examines_the_appended_tokens_and_still_refuses_every_different_history() {
        let mut l = ledger(&[1, 2, 3]);
        let mut consumed: Vec<i32> = Vec::with_capacity(64);
        consumed.extend_from_slice(&[1, 2, 3]);
        assert!(l.agrees_with(&consumed));
        grow_both_histories_for_a_hundred_rounds(&mut l, &mut consumed);
        // the controller's newest token differs from the ledger's, or its length does
        let n = consumed.len();
        consumed[n - 1] ^= 1;
        assert!(!l.agrees_with(&consumed), "newest token differs");
        consumed[n - 1] ^= 1;
        assert!(l.agrees_with(&consumed), "restored");
        assert!(!l.agrees_with(&consumed[..n - 1]));
        assert_the_periodic_full_pass_finds_a_rewritten_token(&mut l, &mut consumed);
        assert!(l.agrees_with(&consumed));
        // another buffer with the same contents agrees, another buffer with different contents does not (whatever was
        // remembered)
        let copy = consumed.clone();
        assert!(l.agrees_with(&copy));
        let mut other = copy.clone();
        other[0] = 99;
        assert!(!l.agrees_with(&other));
        assert!(l.agrees_with(&copy));
    }

    fn grow_both_histories_for_a_hundred_rounds(l: &mut ServeLedger, consumed: &mut Vec<i32>) {
        // rounds: both histories grow by the committed tokens, the memo only needs the new ones
        for round in 0..100 {
            let t = [10 + round, 11 + round];
            l.committed.extend_from_slice(&t);
            consumed.extend_from_slice(&t);
            assert!(l.agrees_with(consumed), "round {round}");
            assert!(
                l.validate_current(consumed, 7, consumed.len() as i64, consumed.len() as u64).is_ok(),
                "round {round}"
            );
        }
    }

    fn assert_the_periodic_full_pass_finds_a_rewritten_token(l: &mut ServeLedger, consumed: &mut [i32]) {
        // an old token rewritten in place (no owner does this) is found by the periodic full pass
        let n = consumed.len();
        consumed[n - 2] ^= 1;
        let found = (1..=crate::qwen_forward::token_memo::FULL_EVERY + 1).find(|_| !l.agrees_with(consumed));
        assert!(found.is_some(), "the full pass must find the rewritten token");
        consumed[n - 2] ^= 1;
    }

    #[test]
    fn a_published_window_appends_exactly_the_accepted_inputs_and_cleans_the_ledger() {
        let mut l = ledger(&[1, 2]);
        l.begin_window(2, &[3, 4, 5], &[1, 2], 2).unwrap();
        assert!(l.is_dirty());
        l.commit_enqueued(2).unwrap();
        l.published(2, &[3, 4]).unwrap();
        assert_eq!(l.committed(), &[1, 2, 3, 4]);
        assert!(!l.is_dirty());
        // the next window continues at the new position
        assert!(l.validate_current(&[1, 2, 3, 4], 9, 4, 4).is_ok());
        assert_eq!(l.checkpoint(4), Ok(LedgerCheckpoint { committed_len: 4, position: 4 }));
    }

    #[test]
    fn window_state_machine_refuses_out_of_order_calls() {
        let mut l = ledger(&[1, 2]);
        assert_eq!(l.commit_enqueued(1), Err(Error::IdentityMismatch));
        assert_eq!(l.published(2, &[3]), Err(Error::IdentityMismatch));
        l.begin_window(2, &[3, 4], &[1, 2], 2).unwrap();
        // a second window while one is open
        assert_eq!(l.begin_window(2, &[3, 4], &[1, 2], 2), Err(Error::IdentityMismatch));
        assert_eq!(l.commit_enqueued(0), Err(Error::IdentityMismatch));
        assert_eq!(l.commit_enqueued(3), Err(Error::IdentityMismatch));
        l.commit_enqueued(1).unwrap();
        // the published prefix must be the one that was enqueued, at the enqueued position
        assert_eq!(l.published(2, &[3, 4]), Err(Error::IdentityMismatch));
        assert_eq!(l.published(3, &[3]), Err(Error::IdentityMismatch));
        l.published(2, &[3]).unwrap();
        assert_eq!(l.committed(), &[1, 2, 3]);
    }

    #[test]
    fn window_must_stay_inside_the_context() {
        let mut l = ServeLedger::new(vec![1, 2], 4).unwrap();
        assert_eq!(l.begin_window(2, &[3, 4, 5], &[1, 2], 2), Err(Error::InvalidPosition));
        assert!(!l.is_dirty());
        assert_eq!(l.begin_window(2, &[3; 9], &[1, 2], 2), Err(Error::InvalidDimension));
        assert_eq!(l.begin_window(2, &[3, 248_320], &[1, 2], 2), Err(Error::InvalidToken));
        assert_eq!(l.begin_window(2, &[], &[1, 2], 2), Err(Error::InvalidDimension));
        l.begin_window(2, &[3, 4], &[1, 2], 2).unwrap();
    }

    #[test]
    fn restore_before_publication_keeps_the_prefix_and_marks_the_owners_for_repair() {
        let mut l = ledger(&[1, 2]);
        let cp = l.checkpoint(2).unwrap();
        l.begin_window(2, &[3, 4], &[1, 2], 2).unwrap();
        l.restore(&cp, 2).unwrap();
        assert_eq!(l.committed(), &[1, 2]);
        assert!(l.is_dirty(), "the window's provisional effects still need the physical rollback");
        assert!(!l.is_failed());
        l.repaired();
        assert!(!l.is_dirty());
        l.begin_window(2, &[3], &[1, 2], 2).unwrap();
    }

    #[test]
    fn restore_after_an_enqueued_or_published_commit_poisons_the_ledger() {
        let mut l = ledger(&[1, 2]);
        let cp = l.checkpoint(2).unwrap();
        l.begin_window(2, &[3, 4], &[1, 2], 2).unwrap();
        l.commit_enqueued(2).unwrap();
        assert_eq!(l.restore(&cp, 2), Err(Error::IdentityMismatch));
        assert!(l.is_failed());
        assert_eq!(l.validate_current(&[1, 2], 3, 2, 2), Err(Error::IdentityMismatch));
        // published, then a stale restore
        let mut l = ledger(&[1, 2]);
        let cp = l.checkpoint(2).unwrap();
        l.begin_window(2, &[3, 4], &[1, 2], 2).unwrap();
        l.commit_enqueued(2).unwrap();
        l.published(2, &[3, 4]).unwrap();
        assert_eq!(l.restore(&cp, 4), Err(Error::IdentityMismatch));
        assert!(l.is_failed());
    }

    #[test]
    fn checkpoint_requires_an_idle_ledger_that_matches_the_session() {
        let mut l = ledger(&[1, 2]);
        assert_eq!(l.checkpoint(3), Err(Error::IdentityMismatch));
        l.begin_window(2, &[3], &[1, 2], 2).unwrap();
        assert_eq!(l.checkpoint(2), Err(Error::IdentityMismatch));
        l.poison();
        assert_eq!(l.checkpoint(2), Err(Error::IdentityMismatch));
    }
}
