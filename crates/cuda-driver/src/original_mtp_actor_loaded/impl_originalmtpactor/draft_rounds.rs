//! The draft rounds of `OriginalMtpActor` (STRA-338): `draft`, `draft_first` and the verifier-window forms, each taking
//! the draft-round DTOs of `original_mtp_draft_round.rs`.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpActor<'ctx> {
    pub(in super::super) fn staged_coupled(&self) -> Option<(SamplerParams, Box<[i32; 4096]>)> {
        self.coupled.staged_host_values().map(|(p, h)| (*p, Box::new(*h)))
    }

    /// `draft(T, tokens, p, a, drafts, ...)` over a completed verifier window.
    /// `max_drafts` and the coupled request come from this actor's settings.
    pub fn draft_from_verifier(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: AcceptedWindow<'ctx>,
        min_probability: f32,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        let DraftTarget { ring, prior, policy } = target;
        let AcceptedWindow { window, selection, accepted_row } = window;
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.draft_from_verifier(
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
    pub fn launch_draft_from_verifier(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: AcceptedWindow<'ctx>,
        min_probability: f32,
        after: Option<&mut crate::OriginalGpuEvent<'ctx>>,
    ) -> Result<()> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        let DraftTarget { ring, prior, policy } = target;
        let AcceptedWindow { window, selection, accepted_row } = window;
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
    pub fn draft_first_from_verifier(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: RepeatRowWindow<'ctx>,
        min_probability: f32,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        let DraftTarget { ring, prior, policy } = target;
        let RepeatRowWindow { window, selection, rows } = window;
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.draft_first_from_verifier(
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
    pub fn draft(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: AcceptedWindow<'ctx>,
        min_probability: f32,
        output: DraftOutput<'_>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        let sampling = DraftSampling { min_probability, max_drafts, coupled };
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.draft_public(target, window, sampling, output)
    }

    /// Public array form of `draft_first`.
    pub fn draft_first(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: RepeatRowWindow<'ctx>,
        min_probability: f32,
        output: DraftOutput<'_>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let staged = self.staged_coupled();
        let coupled = staged.as_ref().map(|(p, h)| (*p, &**h));
        let max_drafts = self.settings.max_drafts();
        let sampling = DraftSampling { min_probability, max_drafts, coupled };
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.draft_first_public(target, window, sampling, output)
    }

    /// `~MtpDrafter()`: stream drain, graphs and owners via the drafter's
    /// closure order, then the retained weights (dropped last).
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.coupled.close();
        self.drafter.take().map_or(Ok(()), OriginalMtpDrafter::close)
    }
}
