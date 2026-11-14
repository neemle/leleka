//! The drafter's side of a kept verifier bank (`LELEKA_DECODE_GRAPH_REUSE`, docs/experiments/decode-graph-reuse.md).

use super::{Error, OriginalMtpDrafter, Result};

impl<'ctx> OriginalMtpDrafter<'ctx> {
    /// End of a request over a verifier bank that STAYS (`LELEKA_DECODE_GRAPH_REUSE`,
    /// docs/experiments/decode-graph-reuse.md): the state keyed on the request goes, the programs bound to the bank do
    /// not. Drain the draft stream, forget a draft that was launched and never finished (its ring mutation stays open,
    /// as in `release_verifier_bindings`) and drop the verifier window the last round staged (the tail owner keeps it
    /// until the next stage, and after the bank's re-arm it is a window of an older generation). The cached round
    /// programs, the direct mode, the ring owner and the policy key stay: they name the bank's final-R span and the
    /// draft ring, both unchanged for the same bank, and `stage_round` refuses a window at another address.
    pub fn end_request_keep_bank(&mut self) -> Result<()> {
        self.validate_context(self.context)?;
        self.stream.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
        self.in_flight = None;
        let source = self.full.as_ref().ok_or(Error::ContextPoisoned)?.release_staged_source();
        if source.is_err() {
            self.failed = true;
        }
        source
    }
}
