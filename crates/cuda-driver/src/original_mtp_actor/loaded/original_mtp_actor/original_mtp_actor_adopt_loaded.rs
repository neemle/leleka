//! Adoption and accessors of the MTP draft actor: takes the loaded drafter, ring and weights, verifies them against the
//! plan and load evidence, sets up coupled drafting, and exposes the settings, restore and end-of-request calls.

use super::{
    ActorRefusal, Context, CoupledDraftHost, CoupledPlan, CoupledPreference, CoupledSetupReceipt, DraftSettings, Error,
    KvPlan, LoadedOwners, MtpInt8Snapshot, MtpOriginalInt8, OriginalMtpActor, OriginalMtpDrafter,
    OriginalMtpLoadEvidence, OriginalMtpLoadFailure, OriginalMtpLoadPlan, OriginalMtpLoadedParts,
    OriginalMtpRetainedFullWeights, Result, SamplerParams, SetupDisposition, inconsistent, mismatch, setup_disposition,
};

impl<'ctx> OriginalMtpActor<'ctx> {
    /// End of `MtpDrafter::load` + `bind`: take ownership of the assembled
    /// drafter and verify, against the owners themselves, every fact the plan
    /// and the evidence claim. `ring` is only inspected (it stays with the
    /// draft session). On refusal the drafter is closed before returning.
    pub fn adopt(
        context: &'ctx Context<'ctx>,
        plan: OriginalMtpLoadPlan,
        parts: OriginalMtpLoadedParts<'_, 'ctx>,
        evidence: OriginalMtpLoadEvidence,
    ) -> std::result::Result<Self, OriginalMtpLoadFailure> {
        let OriginalMtpLoadedParts { drafter, ring, weights } = parts;
        let mut drafter = drafter;
        let mut owners = LoadedOwners { drafter: &mut drafter, ring, weights: &weights };
        match Self::admit(context, &plan, &mut owners, evidence) {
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

    pub(in super::super) fn admit(
        context: &'ctx Context<'ctx>,
        plan: &OriginalMtpLoadPlan,
        owners: &mut LoadedOwners<'_, 'ctx>,
        evidence: OriginalMtpLoadEvidence,
    ) -> std::result::Result<(KvPlan, SetupDisposition, CoupledDraftHost), OriginalMtpLoadFailure> {
        let capture = *plan.capture();
        Self::check_loaded(context, &capture, owners, evidence)?;
        let LoadedOwners { drafter, ring, weights } = owners;
        // The retained state's ACTUAL mode, not a configured one: window ring
        // as planned, or the Original fully-resident retry.
        let kv = plan
            .admit_ring(ring.fully_resident().map_err(inconsistent)?)
            .map_err(|e| OriginalMtpLoadFailure::new(e.message(), None))?;
        let (disposition, host) = Self::coupled_setup(context, plan, &capture, drafter, weights)?;
        Ok((kv, disposition, host))
    }

    /// The loaded drafter, ring and weights agree with the capture and with the load evidence.
    fn check_loaded(
        context: &'ctx Context<'ctx>,
        capture: &crate::original_mtp_loader::OriginalMtpCapture,
        owners: &mut LoadedOwners<'_, 'ctx>,
        evidence: OriginalMtpLoadEvidence,
    ) -> std::result::Result<(), OriginalMtpLoadFailure> {
        let LoadedOwners { drafter, ring, weights } = owners;
        drafter.validate_context(context).map_err(inconsistent)?;
        ring.validate_context(context).map_err(inconsistent)?;
        weights.validate_context(context).map_err(inconsistent)?;
        if drafter.loaded_max_t().map_err(inconsistent)? as u64 != capture.max_t {
            return Err(mismatch("max_t differs from the loaded drafter"));
        }
        // `cudaGetDevice` at load: capture, context and ledger must agree.
        if context.device_ordinal() != capture.device || evidence.device != capture.device {
            return Err(mismatch("the drafter's device differs from the captured one"));
        }
        if weights.id_vocabulary() as u64 != capture.vocabulary {
            return Err(mismatch("the draft vocabulary differs from output.weight"));
        }
        // Both directions: a bound subset must be the loaded draft head and
        // the loaded draft head must be the bound subset.
        if weights.subset_rows() != evidence.draft_vocabulary {
            return Err(mismatch("the draft head differs from the retained weights"));
        }
        Ok(())
    }

    /// coupled setup: preference -> plan -> literal disposition -> layout
    fn coupled_setup(
        context: &'ctx Context<'ctx>,
        plan: &OriginalMtpLoadPlan,
        capture: &crate::original_mtp_loader::OriginalMtpCapture,
        drafter: &mut OriginalMtpDrafter<'ctx>,
        weights: &OriginalMtpRetainedFullWeights<'ctx>,
    ) -> std::result::Result<(SetupDisposition, CoupledDraftHost), OriginalMtpLoadFailure> {
        let subset = weights.subset_rows();
        let mut preference = CoupledPreference::from_observed_env(None);
        preference.set(capture.coupled_requested);
        let disposition = setup_disposition(&preference, capture.vocabulary as usize, subset);
        let planned =
            plan.coupled(subset.map(|n| n as u64)).map_err(|e| OriginalMtpLoadFailure::new(e.message(), None))?;
        let expected = match planned {
            CoupledPlan::Off => SetupDisposition::Disabled,
            CoupledPlan::ArgmaxVocabularyTooWide => SetupDisposition::ArgmaxFallback,
            CoupledPlan::Allocate { .. } => SetupDisposition::NeedsActualDeviceSetup,
        };
        let layout_coupled = drafter.loaded_coupled().map_err(inconsistent)?;
        if disposition != expected || layout_coupled != (disposition == SetupDisposition::NeedsActualDeviceSetup) {
            return Err(mismatch("the coupled resources do not match the setup plan"));
        }
        let mut host = CoupledDraftHost::unselected();
        if disposition == SetupDisposition::NeedsActualDeviceSetup {
            host.arm(Self::coupled_receipt(context, disposition, layout_coupled)?);
        }
        Ok((disposition, host))
    }

    fn coupled_receipt(
        context: &'ctx Context<'ctx>,
        disposition: SetupDisposition,
        layout_coupled: bool,
    ) -> std::result::Result<CoupledSetupReceipt, OriginalMtpLoadFailure> {
        // setup_coupled ends with cudaDeviceSynchronize before coupled_ok.
        context
            .synchronize()
            .map_err(|e| OriginalMtpLoadFailure::new("mtp: coupled setup: device synchronize failed", Some(e)))?;
        CoupledSetupReceipt::after_setup(disposition, layout_coupled, true)
            .ok_or_else(|| mismatch("the coupled setup receipt was not issued"))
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
        self.drafter.as_ref().ok_or(Error::ContextPoisoned)?.validate_context(c)
    }
    pub fn is_failed(&self) -> bool {
        self.drafter.as_ref().is_none_or(OriginalMtpDrafter::is_failed)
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
            SetupDisposition::NeedsActualDeviceSetup => line.push_str("; coupled draft sampling on"),
            SetupDisposition::ArgmaxFallback => line.push_str("; coupled sampler too wide, argmax drafts"),
            SetupDisposition::Disabled => {}
        }
        line
    }

    /// `idle()`: synchronize the capture stream (`cs_`) and nothing else.
    pub fn idle(&mut self) -> Result<()> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.idle_public()
    }

    /// Scalar draft K/V prefill on the actor's own scalar owner (short prompts; see
    /// `OriginalMtpDrafter::record_scalar_prefill`).
    pub fn record_scalar_prefill<'arena, 'loan>(
        &mut self,
        residual: &mut crate::OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        run: &mut crate::RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        rows: crate::PrefillRows<'_>,
        sources: crate::ScalarDraftKvSources<'_, 'ctx>,
    ) -> Result<crate::DraftKvOutcome> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.record_scalar_prefill(residual, run, rows, sources)
    }

    /// Release everything the drafter bound to the verifier bank of the request that just ended (see
    /// `OriginalMtpDrafter::release_verifier_bindings`). Call it before the verifier is closed.
    pub fn release_verifier_bindings(&mut self) -> Result<()> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.release_verifier_bindings()
    }

    /// The end of a request over a verifier bank that stays (see `OriginalMtpDrafter::end_request_keep_bank`).
    pub fn end_request_keep_bank(&mut self) -> Result<()> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.end_request_keep_bank()
    }

    /// `kv_restore(upto)`: refill the draft ring's window for a sequence that
    /// continues at `upto` from the host pages `prior` authenticates. A no-op
    /// when the ring is fully resident, exactly as in Original.
    pub fn kv_restore(&mut self, ring: &mut MtpOriginalInt8<'ctx>, prior: &MtpInt8Snapshot, upto: i64) -> Result<()> {
        self.drafter.as_mut().ok_or(Error::ContextPoisoned)?.resume_public_kv(ring, prior, upto)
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
        self.coupled.set_draft_history(tail, next).map_err(|_| Error::InvalidQwenShape)
    }
}
