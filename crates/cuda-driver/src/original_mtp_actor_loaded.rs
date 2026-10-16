//! Loaded `strata::core::MtpDrafter` (mtp.hpp / mtp.cpp), child of
//! `original_mtp_actor`. It adopts the owners that load/bind produced and links
//! them to the header surface (`idle`, `device`, `kv_restore`, `set_*`,
//! `first_needed`, `draft`, `draft_first`, `set_draft_sampling`,
//! `set_draft_history`, `coupled`, `vram_bytes`).
//!
//! What it owns: the graph-owning `OriginalMtpDrafter` (which in turn owns the
//! capture stream, scalar-prefill graphs, mapped staging and the one scratch
//! arena), the retained weights over the RT banks, the coupled host policy and
//! the planned/admitted resource figures. What it does not own: the INT8 draft
//! ring. In the Rust port the ring is born from the same shared layout but is
//! the canonical state of the draft session (conversation snapshots restore it),
//! so every operation that touches it borrows it from that session.

use super::{ActorRefusal, DraftSettings};
use crate::original_mtp_bank::OriginalMtpLoadFailure;
use crate::original_mtp_coupled::{
    CoupledDraftHost, CoupledPreference, CoupledSetupReceipt, SetupDisposition, setup_disposition,
};
use crate::original_mtp_draft_head::OriginalMtpDraftHead;
use crate::original_mtp_loader::{CoupledPlan, KvPlan, OriginalMtpLoadPlan};
use crate::{
    CompletedOriginalMtpDraft, Context, Error, MtpInt8Snapshot, MtpOriginalInt8,
    NativeHeadSelection, OriginalMtpDrafter, OriginalMtpFullPolicy, OriginalMtpRetainedFullWeights,
    OriginalVerifyWindow, Result, SamplerParams,
};
use std::rc::Rc;

fn inconsistent(cause: Error) -> OriginalMtpLoadFailure {
    OriginalMtpLoadFailure::new("mtp: the loaded owners are inconsistent", Some(cause))
}
fn mismatch(what: &'static str) -> OriginalMtpLoadFailure {
    OriginalMtpLoadFailure::new(format!("mtp: {what}"), None)
}

/// `vram_` bookkeeping: the Original adds every allocation of `load`/`bind` to
/// one counter. Here the figure is the context's own allocation ledger across
/// the assembly (ring, scratch arena, subset head, ...) plus the bytes of the
/// banks the caller loaded earlier (`preloaded_bytes`, taken from the bank
/// itself), so it cannot be asserted by a caller.
pub struct OriginalMtpLoadMeter {
    allocated: usize,
    device: i32,
}
impl OriginalMtpLoadMeter {
    pub fn start(context: &Context<'_>) -> Self {
        Self {
            allocated: context.allocated_bytes(),
            device: context.device_ordinal(),
        }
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
        let vram = (vram as u64)
            .checked_add(preloaded_bytes)
            .ok_or_else(|| mismatch("the load ledger overflows"))?;
        Ok(OriginalMtpLoadEvidence {
            vram_bytes: vram,
            device: self.device,
            draft_vocabulary: draft_head.map(OriginalMtpDraftHead::count),
        })
    }
}

/// Facts observed across one load; only `OriginalMtpLoadMeter::finish` makes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginalMtpLoadEvidence {
    vram_bytes: u64,
    device: i32,
    draft_vocabulary: Option<usize>,
}

pub struct OriginalMtpActor<'ctx> {
    // Field order is destructor order: the drafter (stream drain, graphs,
    // scratch and mapped owners) goes before the weights it reads.
    drafter: Option<OriginalMtpDrafter<'ctx>>,
    weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
    context: &'ctx Context<'ctx>,
    settings: DraftSettings,
    plan: OriginalMtpLoadPlan,
    kv: KvPlan,
    coupled: Box<CoupledDraftHost>,
    disposition: SetupDisposition,
    device: i32,
    vram: u64,
    draft_vocabulary: Option<usize>,
}

impl<'ctx> OriginalMtpActor<'ctx> {
    /// End of `MtpDrafter::load` + `bind`: take ownership of the assembled
    /// drafter and verify, against the owners themselves, every fact the plan
    /// and the evidence claim. `ring` is only inspected (it stays with the
    /// draft session). On refusal the drafter is closed before returning.
    pub fn adopt(
        context: &'ctx Context<'ctx>,
        plan: OriginalMtpLoadPlan,
        drafter: OriginalMtpDrafter<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        evidence: OriginalMtpLoadEvidence,
    ) -> std::result::Result<Self, OriginalMtpLoadFailure> {
        let mut drafter = drafter;
        match Self::admit(context, &plan, &mut drafter, ring, &weights, evidence) {
            Ok((kv, disposition, coupled)) => Ok(Self {
                drafter: Some(drafter),
                weights,
                context,
                settings: DraftSettings::default(),
                kv,
                coupled: Box::new(coupled),
                disposition,
                device: evidence.device,
                vram: evidence.vram_bytes,
                draft_vocabulary: evidence.draft_vocabulary,
                plan,
            }),
            Err(failure) => {
                let _ = drafter.close();
                Err(failure)
            }
        }
    }

    fn admit(
        context: &'ctx Context<'ctx>,
        plan: &OriginalMtpLoadPlan,
        drafter: &mut OriginalMtpDrafter<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        weights: &OriginalMtpRetainedFullWeights<'ctx>,
        evidence: OriginalMtpLoadEvidence,
    ) -> std::result::Result<(KvPlan, SetupDisposition, CoupledDraftHost), OriginalMtpLoadFailure>
    {
        let capture = *plan.capture();
        drafter.validate_context(context).map_err(inconsistent)?;
        ring.validate_context(context).map_err(inconsistent)?;
        weights.validate_context(context).map_err(inconsistent)?;
        if drafter.loaded_max_t().map_err(inconsistent)? as u64 != capture.max_t {
            return Err(mismatch("max_t differs from the loaded drafter"));
        }
        // `cudaGetDevice` at load: capture, context and ledger must agree.
        if context.device_ordinal() != capture.device || evidence.device != capture.device {
            return Err(mismatch(
                "the drafter's device differs from the captured one",
            ));
        }
        if weights.id_vocabulary() as u64 != capture.vocabulary {
            return Err(mismatch("the draft vocabulary differs from output.weight"));
        }
        // Both directions: a bound subset must be the loaded draft head and
        // the loaded draft head must be the bound subset.
        if weights.subset_rows() != evidence.draft_vocabulary {
            return Err(mismatch("the draft head differs from the retained weights"));
        }
        // The retained state's ACTUAL mode, not a configured one: window ring
        // as planned, or the Original fully-resident retry.
        let kv = plan
            .admit_ring(ring.fully_resident().map_err(inconsistent)?)
            .map_err(|e| OriginalMtpLoadFailure::new(e.message(), None))?;

        // coupled setup: preference -> plan -> literal disposition -> layout
        let subset = weights.subset_rows();
        let mut preference = CoupledPreference::from_observed_env(None);
        preference.set(capture.coupled_requested);
        let disposition = setup_disposition(&preference, capture.vocabulary as usize, subset);
        let planned = plan
            .coupled(subset.map(|n| n as u64))
            .map_err(|e| OriginalMtpLoadFailure::new(e.message(), None))?;
        let expected = match planned {
            CoupledPlan::Off => SetupDisposition::Disabled,
            CoupledPlan::ArgmaxVocabularyTooWide => SetupDisposition::ArgmaxFallback,
            CoupledPlan::Allocate { .. } => SetupDisposition::NeedsActualDeviceSetup,
        };
        let layout_coupled = drafter.loaded_coupled().map_err(inconsistent)?;
        if disposition != expected
            || layout_coupled != (disposition == SetupDisposition::NeedsActualDeviceSetup)
        {
            return Err(mismatch(
                "the coupled resources do not match the setup plan",
            ));
        }
        let mut host = CoupledDraftHost::unselected();
        if disposition == SetupDisposition::NeedsActualDeviceSetup {
            // setup_coupled ends with cudaDeviceSynchronize before coupled_ok.
            context.synchronize().map_err(|e| {
                OriginalMtpLoadFailure::new(
                    "mtp: coupled setup: device synchronize failed",
                    Some(e),
                )
            })?;
            let receipt = CoupledSetupReceipt::after_setup(disposition, layout_coupled, true)
                .ok_or_else(|| mismatch("the coupled setup receipt was not issued"))?;
            host.arm(receipt);
        }
        Ok((kv, disposition, host))
    }

    /// `device()`.
    pub fn device(&self) -> i32 {
        self.device
    }
    /// `vram_bytes()`: the context ledger across load and bind.
    pub fn vram_bytes(&self) -> u64 {
        self.vram
    }
    /// The admitted draft-state plan (window ring, or the resident retry).
    pub fn kv_plan(&self) -> &KvPlan {
        &self.kv
    }
    pub fn load_plan(&self) -> &OriginalMtpLoadPlan {
        &self.plan
    }
    pub fn draft_vocabulary(&self) -> Option<usize> {
        self.draft_vocabulary
    }
    pub fn max_t(&self) -> u64 {
        self.plan.capture().max_t
    }
    pub fn settings(&self) -> &DraftSettings {
        &self.settings
    }
    pub fn set_prompt_len(&mut self, n: i64) {
        self.settings.set_prompt_len(n);
    }
    pub fn set_max_drafts(&mut self, k: i32) {
        self.settings.set_max_drafts(k);
    }
    /// `first_needed()` over the ADMITTED effective window.
    pub fn first_needed(&self) -> std::result::Result<i64, ActorRefusal> {
        self.settings.first_needed(self.kv.effective_window as i64)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.weights.validate_context(c)?;
        self.drafter
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)
    }
    pub fn is_failed(&self) -> bool {
        self.drafter
            .as_ref()
            .is_none_or(OriginalMtpDrafter::is_failed)
    }
    /// stderr line of `load`, for the operator log.
    pub fn load_report(&self) -> String {
        let bank = self.plan.weight_bank();
        let mib = |n: u64| n as f64 / 1_048_576.0;
        let mut line = format!(
            "strata mtp: draft layer loaded, {:.0} MiB of VRAM (experts {:.0}, dense {:.0})",
            mib(self.vram),
            mib(bank.expert_device_bytes),
            mib(bank.dense_file_bytes)
        );
        if let Some(n) = self.draft_vocabulary {
            line.push_str(&format!("; draft head over {n} tokens"));
        }
        match self.disposition {
            SetupDisposition::NeedsActualDeviceSetup => {
                line.push_str("; coupled draft sampling on")
            }
            SetupDisposition::ArgmaxFallback => {
                line.push_str("; coupled sampler too wide, argmax drafts")
            }
            SetupDisposition::Disabled => {}
        }
        line
    }

    /// `idle()`: synchronize the capture stream (`cs_`) and nothing else.
    pub fn idle(&mut self) -> Result<()> {
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .idle_public()
    }

    /// Scalar draft K/V prefill on the actor's own scalar owner (short prompts; see `OriginalMtpDrafter::record_scalar_prefill`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_scalar_prefill<'arena, 'loan>(
        &mut self,
        residual: &mut crate::OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut crate::NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        retained: Rc<crate::OriginalMtpRetainedScalarWeights<'ctx>>,
        policy: &crate::OriginalMtpScalarPolicy,
        cancelled: impl FnMut() -> bool,
    ) -> Result<crate::DraftKvOutcome> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.record_scalar_prefill(
            residual, workspace, ring, prior, tokens, cell0, first_needed, retained, policy, cancelled,
        )
    }

    /// Release everything the drafter bound to the verifier bank of the request that just ended (see
    /// `OriginalMtpDrafter::release_verifier_bindings`). Call it before the verifier is closed.
    pub fn release_verifier_bindings(&mut self) -> Result<()> {
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .release_verifier_bindings()
    }

    /// `kv_restore(upto)`: refill the draft ring's window for a sequence that
    /// continues at `upto` from the host pages `prior` authenticates. A no-op
    /// when the ring is fully resident, exactly as in Original.
    pub fn kv_restore(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        upto: i64,
    ) -> Result<()> {
        self.drafter
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .resume_public_kv(ring, prior, upto)
    }

    /// `coupled()`.
    pub fn coupled(&self) -> bool {
        self.coupled.is_active()
    }
    /// `set_draft_sampling`: a no-op unless coupled setup succeeded.
    pub fn set_draft_sampling(&mut self, params: &SamplerParams) {
        self.coupled.set_draft_sampling(params);
    }
    /// `set_draft_history`: `tail` is what the session holds after the commit,
    /// `next` the window's pick at the last accepted row.
    pub fn set_draft_history(&mut self, tail: &[i32], next: i32) -> Result<()> {
        self.coupled
            .set_draft_history(tail, next)
            .map_err(|_| Error::InvalidQwenShape)
    }

    fn staged_coupled(&self) -> Option<(SamplerParams, Box<[i32; 4096]>)> {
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
    fn close_inner(&mut self) -> Result<()> {
        self.coupled.close();
        self.drafter
            .take()
            .map_or(Ok(()), OriginalMtpDrafter::close)
    }
}
impl Drop for OriginalMtpActor<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
