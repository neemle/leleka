//! Methods of `OriginalMtpLoadMeter`: `start`, `finish`. Functions: `inconsistent`, `mismatch`.
//! Split out of `loaded` to keep its files under the line limit.

use super::{
    Context, Error, OriginalMtpDraftHead, OriginalMtpLoadEvidence, OriginalMtpLoadFailure, OriginalMtpLoadMeter,
};

pub(super) fn inconsistent(cause: Error) -> OriginalMtpLoadFailure {
    OriginalMtpLoadFailure::new("mtp: the loaded owners are inconsistent", Some(cause))
}
pub(super) fn mismatch(what: &'static str) -> OriginalMtpLoadFailure {
    OriginalMtpLoadFailure::new(format!("mtp: {what}"), None)
}
impl OriginalMtpLoadMeter {
    pub fn start(context: &Context<'_>) -> Self {
        Self { allocated: context.allocated_bytes(), device: context.device_ordinal() }
    }
    pub fn finish<'ctx>(
        self,
        context: &Context<'ctx>,
        draft_head: Option<&OriginalMtpDraftHead<'ctx>>,
        preloaded_bytes: u64,
    ) -> std::result::Result<OriginalMtpLoadEvidence, OriginalMtpLoadFailure> {
        if context.is_poisoned() {
            return Err(inconsistent(Error::ContextPoisoned));
        }
        let vram = context
            .allocated_bytes()
            .checked_sub(self.allocated)
            .filter(|_| context.device_ordinal() == self.device)
            .ok_or_else(|| mismatch("the load ledger is not monotonic on its device"))?;
        let vram = (vram as u64).checked_add(preloaded_bytes).ok_or_else(|| mismatch("the load ledger overflows"))?;
        Ok(OriginalMtpLoadEvidence {
            vram_bytes: vram,
            device: self.device,
            draft_vocabulary: draft_head.map(OriginalMtpDraftHead::count),
        })
    }
}
