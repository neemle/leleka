//! One in-flight batch of the resident QSA index: after a verification run, commit_prefix publishes the accepted rows
//! (restoring the start checkpoint and replaying the prefix when only some are accepted) or aborts the batch.

use super::{
    Error, NativeBatchWorkspace, OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, QsaPromptIndexWorkspace, Result,
};

impl<'index, 'weights, 'ctx> OriginalQsaIndexBatch<'index, 'weights, 'ctx> {
    pub fn first_position(&self) -> usize {
        self.start.next_position()
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn commit_prefix(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        workspace: &mut QsaPromptIndexWorkspace<'ctx>,
        accepted: usize,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        if !self.owner.in_flight || self.raw.is_none() || accepted > self.rows {
            return Err(Error::InvalidQwenShape);
        }
        if accepted == self.rows {
            if self.owner.end != self.start.next_position() + self.rows {
                return Err(Error::InvalidQwenShape);
            }
            return self.publish(ws);
        }
        self.owner.restore_private(ws, &self.start)?;
        if accepted > 0 {
            self.replay_accepted(ws, workspace, accepted)?;
        }
        self.owner.end = self.start.next_position() + accepted;
        self.owner.coverage.end.set(self.owner.end);
        self.publish(ws)
    }
    /// Save the image as the new checkpoint, leave the in-flight state and release the raw rows.
    fn publish(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        let saved = self.owner.save(ws)?;
        self.owner.in_flight = false;
        self.owner.unpublished = false;
        if let Some(raw) = self.raw.take() {
            raw.release()?;
        }
        Ok(saved)
    }
    fn replay_accepted(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        workspace: &mut QsaPromptIndexWorkspace<'ctx>,
        accepted: usize,
    ) -> Result<()> {
        let raw = self.raw.as_ref().ok_or(Error::ContextPoisoned)?;
        let rh = raw.handle.ok_or(Error::ContextPoisoned)?;
        let gh = self.gamma.handle.ok_or(Error::ContextPoisoned)?;
        let keys = crate::qsa_prompt_index::resident_program::ReplayKeySpans { raw: rh, gamma: gh };
        self.owner.placed(workspace, |w| w.replay_resident_prefix(self.start.next_position(), accepted, keys, ws))
    }
    pub fn abort(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        workspace: &mut QsaPromptIndexWorkspace<'ctx>,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        self.commit_prefix(ws, workspace, 0)
    }
}
impl Drop for OriginalQsaIndexBatch<'_, '_, '_> {
    fn drop(&mut self) {
        if let Some(b) = self.raw.take() {
            if self.owner.context.is_poisoned() { std::mem::forget(b) } else { drop(b) }
        } // A genuinely drained but abandoned batch is not published. Permit explicit
        // restore of its authentic checkpoint after the exclusive borrow ends, while
        // checkpoint()/new work refuses this unpublished live image. Forgetting the
        // whole batch never runs Drop and leaves in_flight latched.
        self.owner.in_flight = false;
    }
}
