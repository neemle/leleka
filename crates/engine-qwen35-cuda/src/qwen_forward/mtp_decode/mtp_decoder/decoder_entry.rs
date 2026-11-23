//! MtpDecoder: draft warming along known-next edges, and the window entry that picks the batched or scalar window.

use super::{
    Dimension, DraftHeadOwners, Error, KnownNext, ModelBinding, MoeWeightCache, MtpDecoder, MtpInput, MtpSession,
    MtpVerifiedWindow, MtpWindowError, MtpWindowRequest, PrefillStepProduct, QwenSession, Result, StepSessions,
    TargetStepProduct, TokenId, WindowOwners, kv_prefill_host_charge, mtp, reserve,
};

impl MtpDecoder {
    pub(crate) fn new(binding: &ModelBinding) -> Result<Self> {
        Ok(Self { draft: MtpSession::new(binding)?, kv_prefill: None, kv_prefill_host_charge: 0 })
    }

    /// Fresh explicit outer256 policy, using the entire actual framed prompt.
    /// The original Native constructor and retained continuations stay unchanged.
    pub(crate) fn new_kv_prefill(binding: &ModelBinding, target: &QwenSession<'_>, prompt: &[u32]) -> Result<Self> {
        let mut decoder = Self::new(binding)?;
        if prompt.len() == 1 {
            return Ok(decoder);
        }
        let serving_cells = binding.input_constants().bound_cells();
        if !(2..=serving_cells as usize).contains(&prompt.len()) {
            return Err(Error::InvalidDimension);
        }
        // Admit this persistent baseline before allocating the owner/queue.
        let host_charge = kv_prefill_host_charge(prompt.len(), serving_cells)?;
        if host_charge > 512 * 1024 * 1024 {
            return Err(Error::InputAllocation);
        }
        let tokens = prompt_tokens(prompt)?;
        decoder.kv_prefill = Some(mtp::MtpKvPrefill::new(binding, target, &decoder.draft, &tokens)?);
        decoder.kv_prefill_host_charge = host_charge;
        Ok(decoder)
    }

    /// Persistent baseline remains charged while any warming owner is live.
    pub(crate) fn prefill_host_remaining(&self, available: usize) -> Result<usize> {
        available.checked_sub(self.kv_prefill_host_charge).ok_or(Error::InputAllocation)
    }

    /// Require the actual final target head and the jointly published real
    /// draft before the first window; then release the warming certificate.
    pub(crate) fn finish_kv_prefill(
        &mut self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        source: &TargetStepProduct,
        committed: &[u32],
    ) -> Result<()> {
        if let Some(owner) = self.kv_prefill.as_ref() {
            owner.validate_ready(binding, &self.draft, target, source)?;
            self.validate_resume(binding, target, source, committed)?;
            self.kv_prefill = None;
            self.kv_prefill_host_charge = 0;
        }
        Ok(())
    }

    /// Closed admission for the actor's single resident successful prefix.
    /// Checks the actual committed target product and the actual draft prefix;
    /// numerical equality or position alone never mints a reuse capability.
    pub(crate) fn validate_resume(
        &self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        source: &TargetStepProduct,
        committed: &[u32],
    ) -> Result<()> {
        let (token, position, _, origin) = source.mtp_source(binding, target)?;
        if committed.is_empty()
            || committed.len() as u64 > binding.input_constants().bound_cells()
            || position.get().checked_add(1) != Some(committed.len() as u64)
            || committed.last().copied() != Some(token.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let frame = self.draft.frame(binding, position, source.predicted(target)?, origin)?;
        frame.validate(binding, target)?;
        self.draft.prior(&frame)?;
        Ok(())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_prefix_snapshot(
        &self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        source: &TargetStepProduct,
        committed: &[u32],
    ) -> Result<mtp::PrefixDraftSnapshot> {
        self.validate_resume(binding, target, source, committed)?;
        let (_, position, _, origin) = source.mtp_source(binding, target)?;
        let frame = self.draft.frame(binding, position, source.predicted(target)?, origin)?;
        frame.validate(binding, target)?;
        self.draft.test_prefix_snapshot(binding, &frame)
    }

    /// Prefill every known-next prompt edge, except the final prompt product.
    /// A fresh draft starts at position zero; skipped edges cannot be repaired
    /// by silently resetting or creating a later-position draft.
    pub(crate) fn warm(
        &mut self,
        binding: &ModelBinding,
        target: &mut QwenSession<'_>,
        edge: KnownNext<'_, TargetStepProduct>,
        head: DraftHeadOwners<'_, '_, '_, '_>,
    ) -> Result<()> {
        let KnownNext { source, next_token: known_next } = edge;
        let DraftHeadOwners { output, cache } = head;
        let prior = self.draft.checkpoint()?;
        let result = (|| {
            let input = MtpInput::from_target(
                binding,
                target,
                &self.draft,
                KnownNext { source, next_token: known_next },
                cache,
            )?;
            mtp::step(binding, StepSessions { target, draft: &mut self.draft }, input, output, cache)?;
            Ok(())
        })();
        if let Err(error) = result {
            target.note_mtp_failure(&error);
            self.draft.restore(&prior)?;
            return Err(error);
        }
        Ok(())
    }

    /// Resident final target product plus the authoritative first appended input.
    /// This known-next edge commits genuine draft state without an unused head.
    pub(crate) fn warm_retained(
        &mut self,
        binding: &ModelBinding,
        target: &mut QwenSession<'_>,
        edge: KnownNext<'_, TargetStepProduct>,
        cache: &MoeWeightCache<'_>,
    ) -> Result<()> {
        let KnownNext { source, next_token: known_next } = edge;
        let prior = self.draft.checkpoint()?;
        let result = (|| {
            let input = MtpInput::from_target(
                binding,
                target,
                &self.draft,
                KnownNext { source, next_token: known_next },
                cache,
            )?;
            mtp::warm_step(binding, target, &mut self.draft, input, cache)
        })();
        if let Err(error) = result {
            target.note_mtp_failure(&error);
            self.draft.restore(&prior)?;
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn warm_prefill(
        &mut self,
        binding: &ModelBinding,
        target: &mut QwenSession<'_>,
        edge: KnownNext<'_, PrefillStepProduct>,
        cache: &MoeWeightCache<'_>,
    ) -> Result<()> {
        let KnownNext { source, next_token: known_next } = edge;
        let prior = self.draft.checkpoint()?;
        let result = (|| {
            let input = MtpInput::from_prefill(
                binding,
                target,
                &self.draft,
                KnownNext { source, next_token: known_next },
                cache,
            )?;
            mtp::warm_step(binding, target, &mut self.draft, input, cache)
        })();
        if let Err(error) = result {
            target.note_mtp_failure(&error);
            self.draft.restore(&prior)?;
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn window<'driver>(
        &mut self,
        request: MtpWindowRequest<'_>,
        owners: WindowOwners<'_, 'driver, '_, '_, '_, '_>,
        cancelled: impl FnMut() -> bool,
    ) -> std::result::Result<MtpVerifiedWindow, MtpWindowError> {
        if owners.cache.requires_iq3_mmq_admission() {
            self.window_batched(request, owners, cancelled)
        } else {
            self.window_scalar(request, owners, cancelled)
        }
    }
}

fn prompt_tokens(prompt: &[u32]) -> Result<Vec<TokenId>> {
    let vocabulary = Dimension::new(248320)?;
    let mut tokens = reserve(prompt.len())?;
    for &token in prompt {
        tokens.push(TokenId::new(u64::from(token), vocabulary)?);
    }
    Ok(tokens)
}
