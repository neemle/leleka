//! Construction and validation of OriginalMtpDrafter from a full forward plus a scalar prefill, and the blocking
//! draft and draft_first entry points that launch and finish a draft in one call.

use super::{
    AcceptedWindow, CompletedOriginalMtpDraft, Context, DraftRoundRequest, DraftSampling, DraftTarget, Error,
    OriginalGpuStream, OriginalGraphRegistry, OriginalMtpDrafter, OriginalMtpFullForward, OriginalMtpScalarPrefill,
    RepeatRowWindow, Result, combine, validate_scalar_prefix,
};

impl<'ctx> OriginalMtpDrafter<'ctx> {
    pub fn new(full: OriginalMtpFullForward<'ctx>, mut scalar: OriginalMtpScalarPrefill<'ctx>) -> Result<Self> {
        full.validate_context(scalar.context)?;
        scalar.validate()?;
        if full.inner.max_t != scalar.max_t || scalar.has_pending {
            return Err(Error::InvalidQwenShape);
        }
        let c = scalar.context;
        let max_t = scalar.max_t;
        let stream = scalar.stream.take().ok_or(Error::ContextPoisoned)?;
        let mut result = Self::unregistered(full, scalar, stream);
        let op = (|| {
            result.graphs = Some(OriginalGraphRegistry::new(c, 2 * (max_t + max_t.saturating_sub(2)))?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), result.close_inner());
        }
        Ok(result)
    }
    fn unregistered(
        full: OriginalMtpFullForward<'ctx>,
        scalar: OriginalMtpScalarPrefill<'ctx>,
        stream: OriginalGpuStream<'ctx>,
    ) -> Self {
        Self {
            context: scalar.context,
            max_t: scalar.max_t,
            full: Some(full),
            scalar: Some(scalar),
            graphs: None,
            stream: Some(stream),
            failed: false,
            graph_metadata: 0,
            direct_window_mode: None,
            ring_owner: None,
            policy_key: None,
            in_flight: None,
        }
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, c) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.full.as_ref().ok_or(Error::ContextPoisoned)?.validate_context(c)?;
        validate_scalar_prefix(self.scalar.as_ref().ok_or(Error::ContextPoisoned)?)?;
        self.stream.as_ref().ok_or(Error::ContextPoisoned)?.validate_context(c)
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        Ok(std::mem::size_of::<Self>()
            + self.graphs.as_ref().ok_or(Error::ContextPoisoned)?.metadata_bytes()
            + self.graph_metadata)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    /// Original source does not clamp min_p or turn max_drafts==0 into no work:
    /// draft0 always runs; continuation uses the literal comparison below.
    pub fn draft(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: AcceptedWindow<'ctx>,
        sampling: DraftSampling<'_>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(target, DraftRoundRequest::accepted(window, sampling, false))
    }
    /// The Original repeat-row first draft (`draft_first`), from the drafter's own window rather than a direct one.
    pub fn draft_first(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: RepeatRowWindow<'ctx>,
        sampling: DraftSampling<'_>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(target, DraftRoundRequest::repeat_row(window, sampling, false))
    }
}
