//! Moved out of the parent module by STRA-338: impl OriginalMtpActor (2).

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalMtpActor<'ctx> {

    pub(in super::super) fn staged_coupled(&self) -> Option<(SamplerParams, Box<[i32; 4096]>)> {
        self.coupled
            .staged_host_values()
            .map(|(p, h)| (*p, Box::new(*h)))
    }

    /// `draft(T, tokens, p, a, drafts, ...)` over a completed verifier window.
    /// `max_drafts` and the coupled request come from this actor's settings.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        accepted_row: usize,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .draft_from_verifier(
                ring,
                prior,
                window,
                selection,
                accepted_row,
                max_drafts,
                min_probability,
                policy,
                coupled,
            )
    }

    /// `draft_from_verifier` split around the host's work (`OriginalMtpDrafter::launch_from_verifier`); `after` is the
    /// verifier's pending commit event.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_draft_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        accepted_row: usize,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
        after: Option<&mut crate::OriginalGpuEvent<'ctx>>,
    ) -> Result<()> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.launch_from_verifier(
            ring,
            prior,
            window,
            selection,
            accepted_row,
            max_drafts,
            min_probability,
            policy,
            coupled,
            after,
        )
    }
    /// The read-back half of `launch_draft_from_verifier`.
    pub fn finish_draft_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.finish_from_verifier(ring, prior, policy)
    }

    /// `draft_first(T, R_row, token, cell, ...)`: the Original repeat-row path.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_first_from_verifier(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        rows: usize,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .draft_first_from_verifier(
                ring,
                prior,
                window,
                selection,
                rows,
                max_drafts,
                min_probability,
                policy,
                coupled,
            )
    }

    /// Public array form of `draft` (`drafts`/`probs` out-arguments).
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        accepted_row: usize,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
        drafts: &mut [i32],
        probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let settings = self.settings;
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .draft_public(
                ring,
                prior,
                window,
                selection,
                accepted_row,
                &settings,
                min_probability,
                policy,
                coupled,
                drafts,
                probabilities,
            )
    }

    /// Public array form of `draft_first`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_first(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        rows: usize,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
        drafts: &mut [i32],
        probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let settings = self.settings;
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .draft_first_public(
                ring,
                prior,
                window,
                selection,
                rows,
                &settings,
                min_probability,
                policy,
                coupled,
                drafts,
                probabilities,
            )
    }

    /// `~MtpDrafter()`: stream drain, graphs and owners via the drafter's
    /// closure order, then the retained weights (dropped last).
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.coupled.close();
        self.drafter
            .take()
            .map_or(Ok(()), OriginalMtpDrafter::close)
    }
}
