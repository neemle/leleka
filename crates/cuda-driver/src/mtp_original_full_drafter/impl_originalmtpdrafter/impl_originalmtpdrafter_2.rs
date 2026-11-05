//! Moved out of the parent module by STRA-338: impl OriginalMtpDrafter.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpDrafter<'ctx> {
    pub fn new(
        full: OriginalMtpFullForward<'ctx>,
        mut scalar: OriginalMtpScalarPrefill<'ctx>,
    ) -> Result<Self> {
        full.validate_context(scalar.context)?;
        scalar.validate()?;
        if full.inner.max_t != scalar.max_t || scalar.has_pending {
            return Err(Error::InvalidQwenShape);
        }
        let c = scalar.context;
        let max_t = scalar.max_t;
        let stream = scalar.stream.take().ok_or(Error::ContextPoisoned)?;
        let mut result = Self {
            full: Some(full),
            scalar: Some(scalar),
            graphs: None,
            stream: Some(stream),
            context: c,
            failed: false,
            max_t,
            graph_metadata: 0,
            direct_window_mode: None,
            ring_owner: None,
            policy_key: None,
            in_flight: None,
        };
        let op = (|| {
            result.graphs = Some(OriginalGraphRegistry::new(
                c,
                2 * (max_t + max_t.saturating_sub(2)),
            )?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), result.close_inner());
        }
        Ok(result)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, c) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.full
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)?;
        validate_scalar_prefix(self.scalar.as_ref().ok_or(Error::ContextPoisoned)?)?;
        self.stream
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        Ok(std::mem::size_of::<Self>()
            + self
                .graphs
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .metadata_bytes()
            + self.graph_metadata)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    /// Original source does not clamp min_p or turn max_drafts==0 into no work:
    /// draft0 always runs; continuation uses the literal comparison below.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        a: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(
            ring, prior, window, selection, a, max_drafts, min_p, policy, coupled, None, false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn draft_first(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        rows: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(
            ring,
            prior,
            window,
            selection,
            0,
            max_drafts,
            min_p,
            policy,
            coupled,
            Some(rows),
            false,
        )
    }
}
