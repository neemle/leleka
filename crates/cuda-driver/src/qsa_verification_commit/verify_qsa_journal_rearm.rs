//! The re-arm precondition of the journal (ledger row Q7): between two requests the verifier may keep its recorded
//! graphs only if the QSA journal they hold is quiet.

#[allow(unused_imports)]
use super::*;

impl OriginalVerifyQsaJournal<'_> {
    /// The journal is valid, no window is armed, and all twelve indices and mapped journals are idle, published and
    /// standing at one position. The owners themselves are not touched; a prompt that ran over them in between has
    /// only appended (the stack compares their addresses before it keeps the graphs).
    pub(crate) fn require_idle(&self) -> Result<()> {
        self.validate_context(self.context)?;
        if self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?.armed {
            return Err(Error::InvalidQwenShape);
        }
        let end = self.indices[0].try_borrow().map_err(|_| Error::InvalidQwenShape)?.next_position();
        self.check_idle_at(end)
    }
}
