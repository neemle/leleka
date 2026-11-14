//! The arms of the loaded direct-Down proof on a real binding and session: reference, candidate, cancelled and
//! recovery runs of the same three-row chunk. Pins that a cancelled arm is refused after the copy and leaves the
//! session snapshot untouched, and that the recovery arm after a reset reproduces the reference outputs.

use super::{
    CANCELLED_ON_COPY, DirectDownReport, DirectRun, Error, K, LoadedArms, N, ObservedArm, QwenForward,
    ResetReplaySnapshot, Result, Stage, arm, compare, output_differences, same_outputs, transport_probe,
};

impl LoadedArms<'_, '_, '_> {
    pub(super) fn arm(&mut self, old: bool, cancel_after_copy: bool) -> Result<ObservedArm> {
        arm(self, old, cancel_after_copy)
    }
    pub(super) fn matches_snapshot(&self, initial: &ResetReplaySnapshot) -> Result<bool> {
        Ok(initial.numeric_eq(&self.session.test_reset_replay_snapshot(self.binding)?))
    }
    pub(super) fn precheck(&self) -> Result<ResetReplaySnapshot> {
        self.cache.validate(self.binding, self.context)?;
        self.dense.retained_context(self.binding, self.context)?;
        if !self.cache.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        let initial = self.session.test_reset_replay_snapshot(self.binding)?;
        if !initial.has_prefix(0, [-1, -1]) {
            return Err(Error::IdentityMismatch);
        }
        Ok(initial)
    }
    pub(super) fn reference_and_candidate(&mut self, initial: &ResetReplaySnapshot) -> Result<DirectRun> {
        let (reference, old_packets) = self.arm(true, false)?;
        let original_unchanged = self.matches_snapshot(initial)?;
        let allocated = self.context.allocated_bytes();
        let (candidate, new_packets) = self.arm(false, false)?;
        if [reference.len(), candidate.len(), old_packets.len(), new_packets.len()].iter().any(|n| *n != 3) {
            return Err(Error::IdentityMismatch);
        }
        let (mut differences, mut words) = compare(&old_packets, &new_packets)?;
        differences += output_differences(&reference, &candidate)?;
        words += reference.len() * N;
        Ok(DirectRun { reference, old_packets, original_unchanged, allocated, differences, words })
    }
    /// A cancelled arm is refused after the original copy and leaves the session snapshot untouched.
    pub(super) fn cancelled_arm(&mut self, initial: &ResetReplaySnapshot) -> Result<bool> {
        Ok(matches!(self.arm(false, true), Err(Error::Unsupported(Stage::Executor)))
            && CANCELLED_ON_COPY.get()
            && self.matches_snapshot(initial)?)
    }
    /// After a reset the recovery arm reproduces the reference outputs and the old packets.
    pub(super) fn cancel_and_recover(
        &mut self,
        initial: &ResetReplaySnapshot,
        run: &mut DirectRun,
    ) -> Result<(bool, bool)> {
        let cancelled_after_copy = self.cancelled_arm(initial)?;
        self.session.reset()?;
        let reset_prefix = self.matches_snapshot(initial)?;
        let (recovery, recovered_packets) = self.arm(false, false)?;
        if recovery.len() != 3 || recovered_packets.len() != 3 {
            return Err(Error::IdentityMismatch);
        }
        let (d, n) = compare(&run.old_packets, &recovered_packets)?;
        run.differences += d;
        run.words += n;
        let reset_exact = run.original_unchanged && reset_prefix && same_outputs(&run.reference, &recovery);
        Ok((cancelled_after_copy, reset_exact))
    }
}
impl QwenForward {
    /// ONE genuine loaded binding/fresh session. Every arm independently mints
    /// real three-row chunk/FFN proofs; canceled chunks are dropped unchanged.
    pub(crate) fn test_direct_down_on_loaded<'ctx>(mut arms: LoadedArms<'_, '_, 'ctx>) -> Result<DirectDownReport> {
        let context = arms.context;
        let initial = arms.precheck()?;
        let mut run = arms.reference_and_candidate(&initial)?;
        let (cancelled_after_copy, reset_exact) = arms.cancel_and_recover(&initial, &mut run)?;
        let guards = transport_probe(context)?;
        if run.words != 3 * (2 * K * N + N) {
            return Err(Error::IdentityMismatch);
        }
        Ok(DirectDownReport {
            differences: run.differences,
            words: run.words,
            cancelled_after_copy,
            reset_exact,
            guards,
            allocated_unchanged: run.allocated == context.allocated_bytes(),
        })
    }
}
