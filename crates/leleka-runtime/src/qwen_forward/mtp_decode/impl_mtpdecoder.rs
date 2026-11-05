//! Moved out of the parent module by STRA-338: impl MtpDecoder.

#[allow(unused_imports)]
use super::*;

impl MtpDecoder {
    pub(crate) fn new(binding: &ModelBinding) -> Result<Self> {
        Ok(Self {
            draft: MtpSession::new(binding)?,
            kv_prefill: None,
            kv_prefill_host_charge: 0,
        })
    }

    /// Fresh explicit outer256 policy, using the entire actual framed prompt.
    /// The original Native constructor and retained continuations stay unchanged.
    pub(crate) fn new_kv_prefill(
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        prompt: &[u32],
    ) -> Result<Self> {
        let mut decoder = Self::new(binding)?;
        if prompt.len() == 1 {
            return Ok(decoder);
        }
        if !(2..=crate::qwen_forward::contract::serving_cells() as usize).contains(&prompt.len()) {
            return Err(Error::InvalidDimension);
        }
        // Admit this persistent baseline before allocating the owner/queue.
        let host_charge = kv_prefill_host_charge(prompt.len())?;
        if host_charge > 512 * 1024 * 1024 {
            return Err(Error::InputAllocation);
        }
        let vocabulary = Dimension::new(248320)?;
        let mut tokens = reserve(prompt.len())?;
        for &token in prompt {
            tokens.push(TokenId::new(u64::from(token), vocabulary)?);
        }
        decoder.kv_prefill = Some(mtp::MtpKvPrefill::new(
            binding,
            target,
            &decoder.draft,
            &tokens,
        )?);
        decoder.kv_prefill_host_charge = host_charge;
        Ok(decoder)
    }

    /// Persistent baseline remains charged while any warming owner is live.
    pub(crate) fn prefill_host_remaining(&self, available: usize) -> Result<usize> {
        available
            .checked_sub(self.kv_prefill_host_charge)
            .ok_or(Error::InputAllocation)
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
            || committed.len() as u64 > crate::qwen_forward::contract::serving_cells()
            || position.get().checked_add(1) != Some(committed.len() as u64)
            || committed.last().copied() != Some(token.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let frame = self
            .draft
            .frame(binding, position, source.predicted(target)?, origin)?;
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
        let frame = self
            .draft
            .frame(binding, position, source.predicted(target)?, origin)?;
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
        source: &TargetStepProduct,
        known_next: TokenId,
        output: &OutputStage<'_, '_>,
        cache: &MoeWeightCache<'_>,
    ) -> Result<()> {
        let prior = self.draft.checkpoint()?;
        let result = (|| {
            let input =
                MtpInput::from_target(binding, target, &self.draft, source, known_next, cache)?;
            mtp::step(binding, target, &mut self.draft, input, output, cache)?;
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
        source: &TargetStepProduct,
        known_next: TokenId,
        cache: &MoeWeightCache<'_>,
    ) -> Result<()> {
        let prior = self.draft.checkpoint()?;
        let result = (|| {
            let input =
                MtpInput::from_target(binding, target, &self.draft, source, known_next, cache)?;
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
        source: &PrefillStepProduct,
        known_next: TokenId,
        cache: &MoeWeightCache<'_>,
    ) -> Result<()> {
        let prior = self.draft.checkpoint()?;
        let result = (|| {
            let input =
                MtpInput::from_prefill(binding, target, &self.draft, source, known_next, cache)?;
            mtp::warm_step(binding, target, &mut self.draft, input, cache)
        })();
        if let Err(error) = result {
            target.note_mtp_failure(&error);
            self.draft.restore(&prior)?;
            return Err(error);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window<'driver>(
        &mut self,
        binding: &ModelBinding,
        source: TargetStepProduct,
        target: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        spec: MtpWindowSpec,
        cancelled: impl FnMut() -> bool,
    ) -> std::result::Result<MtpVerifiedWindow, MtpWindowError> {
        if cache.requires_iq3_mmq_admission() {
            self.window_batched(
                binding,
                source,
                target,
                output,
                kar_cache,
                cache,
                dense_cache,
                spec,
                cancelled,
            )
        } else {
            self.window_scalar(
                binding,
                source,
                target,
                output,
                kar_cache,
                cache,
                dense_cache,
                spec,
                cancelled,
            )
        }
    }

    /// Selected only by the existing explicit IQ3 integer/native Down policy.
    /// Draft depth remains configured; target batch capacity is separately
    /// admitted. Only predictions consumed by that capacity are generated/countable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn window_batched<'driver>(
        &mut self,
        binding: &ModelBinding,
        source: TargetStepProduct,
        target: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        mut kar_cache: Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        spec: MtpWindowSpec,
        mut cancelled: impl FnMut() -> bool,
    ) -> std::result::Result<MtpVerifiedWindow, MtpWindowError> {
        source.mtp_source(binding, target)?;
        let first = source.predicted(target)?;
        let source_position = source.position(target)?.get();
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        if spec.remaining == 0 || Some(first) == spec.eos {
            return Ok(MtpVerifiedWindow {
                tokens: Vec::new(),
                latest: source,
                eos: spec.remaining != 0 && Some(first) == spec.eos,
                draft_steps: 0,
            });
        }
        if self.kv_prefill.is_some() || !cache.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch.into());
        }
        let limit = window_limit(source_position, spec.depth, spec.remaining)?;
        let reuse_first_seed = limit > 1 && first_seed_reuse_enabled(cache);
        let seed_host_charge = if reuse_first_seed { self.draft.first_seed_host_charge()? } else { 0 };
        let host_remaining = self.prefill_host_remaining(512 * 1024 * 1024)?;
        let host_remaining = if reuse_first_seed {
            host_remaining.checked_sub(seed_host_charge)
                .ok_or(Error::InputAllocation)?
        } else { host_remaining };
        // Pure complete-state admission before any draft/canonical mutation.
        let capacity = QwenForward::mtp_target_window_capacity(
            binding,
            &source,
            spec.eos,
            target,
            limit,
            if cache.uses_strata_adaptive_experts() {
                // Independent actual CPU wave and ephemeral staging coexist.
                // Both are inside the unchanged 512MiB request admission.
                host_remaining.checked_sub((48 + 16) * 1024 * 1024).ok_or(Error::InputAllocation)?
            } else { host_remaining },
        )?;
        let target_prior = target.checkpoint()?;
        let mut draft_priors = reserve(1)?;
        draft_priors.push(self.draft.checkpoint()?);
        let mut candidates = reserve(limit + 1)?;
        candidates.push(first);
        let mut tokens = reserve(capacity)?;
        let result = (|| {
            let mut previous = None;
            let mut first_seed = None;
            let needed_predictions = needed_draft_predictions(capacity, limit)?;
            for _ in 0..needed_predictions {
                if cancelled() {
                    return Err(MtpWindowError::Cancelled);
                }
                let candidate = *candidates.last().ok_or(Error::IdentityMismatch)?;
                if Some(candidate) == spec.eos {
                    break;
                }
                let input = match previous.as_ref() {
                    Some(product) => {
                        MtpInput::from_previous(binding, target, &self.draft, product, cache)?
                    }
                    None => MtpInput::from_target(
                        binding,
                        target,
                        &self.draft,
                        &source,
                        candidate,
                        cache,
                    )?,
                };
                let seed_frame = if reuse_first_seed && previous.is_none() {
                    Some(input.frame().clone())
                } else { None };
                let product = mtp::step(binding, target, &mut self.draft, input, output, cache)?;
                if let Some(frame) = seed_frame {
                    first_seed = Some((self.draft.checkpoint_first_seed(seed_host_charge)?, frame));
                }
                candidates.push(product.predicted(binding, target)?);
                previous = Some(product);
            }
            drop(previous);
            let draft_steps = candidates.len().checked_sub(1).ok_or(Error::Overflow)?;
            if let Some((seed, frame)) = first_seed {
                // Recheck the authoritative target source before coupled restore.
                source.mtp_source(binding, target)?;
                if source.predicted(target)? != frame.token()
                    || source.position(target)? != frame.position()
                {
                    return Err(Error::IdentityMismatch.into());
                }
                self.draft.restore_first_seed(
                    binding, target, &frame, &seed, &mut draft_priors[0],
                )?;
                // The seed is now the actual committed draft; dropping its extra
                // checkpoint precedes target journal/catchup allocation.
            } else {
                self.draft.restore(&draft_priors[0])?;
                draft_priors.clear();
                // The old speculative epoch is unusable after rewind. Failure
                // rollback retains only this new checkpoint; no nested warm rewind.
                draft_priors.push(self.draft.checkpoint()?);
                if cancelled() {
                    return Err(MtpWindowError::Cancelled);
                }
                let input = MtpInput::from_target(binding, target, &self.draft, &source, first, cache)?;
                mtp::warm_step(binding, target, &mut self.draft, input, cache)?;
            }
            if cancelled() {
                return Err(MtpWindowError::Cancelled);
            }
            let rows = capacity.min(limit).min(candidates.len());
            let mut stage_cancelled = false;
            // Complete the previous refill after genuine draft compute but before
            // target window journal allocation, preserving the shared host cap.
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if cache.uses_strata_adaptive_experts() { cache.poll_strata_adaptive(binding, true)?; }
            let pending_result = {
                let mut observe_cancel = || {
                    let current = cancelled();
                    stage_cancelled |= current;
                    current
                };
                QwenForward::prepare_mtp_target_window(
                    binding,
                    &source,
                    &candidates[..rows],
                    spec.eos,
                    target,
                    output,
                    kar_cache.as_deref_mut(),
                    cache,
                    dense_cache,
                    host_remaining,
                    &mut observe_cancel,
                )
            };
            let pending =
                pending_result.map_err(|error| window_stage_error(error, stage_cancelled))?;
            let accepted = pending.accepted_rows();
            if accepted == 0 || accepted > rows || accepted > capacity || accepted > spec.remaining
            {
                return Err(Error::IdentityMismatch.into());
            }
            // Capacity was reserved before work; accepted IDs/counters are
            // assembled before either owner commits. They stay private on error.
            tokens.extend_from_slice(&candidates[..accepted]);
            let mut stage_cancelled = false;
            let published = {
                let mut observe_cancel = || {
                    let current = cancelled();
                    stage_cancelled |= current;
                    current
                };
                pending.publish_joint_with_gdn_replay(binding, &mut self.draft, cache, Some(dense_cache), &mut observe_cancel)
            };
            let product = published.map_err(|error| window_stage_error(error, stage_cancelled))?;
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if cache.uses_strata_adaptive_experts() {
                cache.poll_strata_adaptive(binding, false)?;
                cache.strata_adaptive_completed_window(binding)?;
            }
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            batch_gpu::after_joint_publish();
            if cancelled() {
                return Err(MtpWindowError::Cancelled);
            }
            let eos = Some(product.predicted(target)?) == spec.eos;
            Ok((product, eos, draft_steps))
        })();
        match result {
            Ok((product, eos, draft_steps)) => Ok(MtpVerifiedWindow {
                tokens,
                latest: product,
                eos,
                draft_steps,
            }),
            Err(error) => {
                if let MtpWindowError::Forward(cause) = error {
                    target.note_mtp_failure(&cause);
                }
                // Attempt BOTH full restores even when the first is refused by
                // poison. Retain the primary error; never return private IDs.
                let target_restore = target.restore_checkpoint(&target_prior);
                let draft_restore = match draft_priors.first() {
                    Some(prior) => self.draft.restore(prior),
                    None => Ok(()), // remint failed before actual catchup
                };
                if let Err(cause) = target_restore {
                    target.note_mtp_failure(&cause);
                }
                #[cfg(test)]
                if target_restore.is_err() || draft_restore.is_err() {
                    eprintln!("MTP candidate rollback primary={error:?} target={target_restore:?} draft={draft_restore:?}");
                }
                let _ = draft_restore;
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window_scalar(
        &mut self,
        binding: &ModelBinding,
        source: TargetStepProduct,
        target: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        mut kar_cache: Option<&mut KarPleCache<'_>>,
        cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
        spec: MtpWindowSpec,
        mut cancelled: impl FnMut() -> bool,
    ) -> std::result::Result<MtpVerifiedWindow, MtpWindowError> {
        source.mtp_source(binding, target)?;
        let first = source.predicted(target)?;
        let source_position = source.position(target)?.get();
        if cancelled() {
            return Err(MtpWindowError::Cancelled);
        }
        if spec.remaining == 0 {
            return Ok(MtpVerifiedWindow {
                tokens: Vec::new(),
                latest: source,
                eos: false,
                draft_steps: 0,
            });
        }
        if Some(first) == spec.eos {
            return Ok(MtpVerifiedWindow {
                tokens: Vec::new(),
                latest: source,
                eos: true,
                draft_steps: 0,
            });
        }
        let limit = window_limit(source_position, spec.depth, spec.remaining)?;
        let target_prior = target.checkpoint()?;
        let mut draft_priors = reserve(1)?;
        draft_priors.push(self.draft.checkpoint()?);
        let mut candidates = reserve(limit + 1)?;
        candidates.push(first);
        let mut tokens = reserve(limit)?;
        let mut latest = Some(source);

        let result = (|| {
            let mut previous = None;
            // All draft work is anchored to the original current target prefix.
            // No source/product accessor from that prefix is used after target advance.
            for _ in 0..limit {
                if cancelled() {
                    return Err(MtpWindowError::Cancelled);
                }
                let candidate = *candidates.last().ok_or(Error::IdentityMismatch)?;
                if Some(candidate) == spec.eos {
                    break;
                }
                let input = match previous.as_ref() {
                    Some(product) => {
                        MtpInput::from_previous(binding, target, &self.draft, product, cache)?
                    }
                    None => MtpInput::from_target(
                        binding,
                        target,
                        &self.draft,
                        latest.as_ref().ok_or(Error::IdentityMismatch)?,
                        candidate,
                        cache,
                    )?,
                };
                let product = mtp::step(binding, target, &mut self.draft, input, output, cache)?;
                candidates.push(product.predicted(binding, target)?);
                previous = Some(product);
            }
            drop(previous);
            let draft_steps = candidates.len() - 1;
            // A matching token does not make its speculative residual/KV the
            // actual target residual/KV. Discard the entire transient chain.
            self.draft.restore(&draft_priors[0])?;
            draft_priors.clear();
            // Rewind increments the draft epoch. The old checkpoint must never
            // be used by failure rollback after real catch-up starts. If minting
            // fails, the draft is already initial and no catch-up has occurred.
            draft_priors.push(self.draft.checkpoint()?);
            let mut expected = first;
            let mut eos = false;
            for candidate in candidates.iter().take(limit) {
                if cancelled() {
                    return Err(MtpWindowError::Cancelled);
                }
                // The authoritative target prediction controls both acceptance
                // and EOS. A draft-only EOS cannot end a target generation.
                if Some(expected) == spec.eos {
                    eos = true;
                    break;
                }
                if *candidate != expected {
                    break;
                }
                let offset = u64::try_from(tokens.len()).map_err(|_| Error::Overflow)?;
                let position = source_position
                    .checked_add(1)
                    .and_then(|p| p.checked_add(offset))
                    .ok_or(Error::Overflow)?;
                // Rebuild persistent cell i from CURRENT actual target R_i and
                // verified token i+1 before target advancement invalidates R_i.
                // Do not call warm(): its nested rewind would invalidate this
                // window's fresh-epoch rollback checkpoint on failure.
                let input = MtpInput::from_target(
                    binding,
                    target,
                    &self.draft,
                    latest.as_ref().ok_or(Error::IdentityMismatch)?,
                    expected,
                    cache,
                )?;
                mtp::warm_step(binding, target, &mut self.draft, input, cache)?;
                if cancelled() {
                    return Err(MtpWindowError::Cancelled);
                }
                let product = QwenForward::step_for_mtp_cached(
                    binding,
                    expected,
                    Position::new(position, crate::qwen_forward::contract::position_dimension())?,
                    target,
                    output,
                    kar_cache.as_deref_mut(),
                    Some(cache),
                    Some(dense_cache),
                )?;
                // Read the new prediction while this product is still current.
                expected = product.predicted(target)?;
                latest = Some(product);
                tokens.push(*candidate);
            }
            if Some(expected) == spec.eos {
                eos = true;
            }
            if cancelled() {
                return Err(MtpWindowError::Cancelled);
            }
            let product = latest.take().ok_or(Error::IdentityMismatch)?;
            // Exactly k real catch-up cells precede the current target product
            // at p+k. Leave that final cell for the next window; neither rejected
            // cells nor any speculative residual survive into its prefix.
            Ok((product, eos, draft_steps))
        })();
        match result {
            Ok((product, eos, draft_steps)) => Ok(MtpVerifiedWindow {
                tokens,
                latest: product,
                eos,
                draft_steps,
            }),
            Err(error) => {
                if let MtpWindowError::Forward(cause) = error {
                    target.note_mtp_failure(&cause);
                }
                // Attempt both restores even when sticky CUDA failure prevents
                // target restoration. Never return any tokens from this branch.
                let target_restore = target.restore_checkpoint(&target_prior);
                let draft_restore = match draft_priors.first() {
                    Some(prior) => self.draft.restore(prior),
                    // Only reachable if remint failed immediately after rewind:
                    // no old-epoch access and the draft is already initial.
                    None => Ok(()),
                };
                target_restore?;
                draft_restore?;
                Err(error)
            }
        }
    }
}
