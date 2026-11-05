//! Moved out of the parent module by STRA-338: impl MtpDecoder (2).

#[allow(unused_imports)]
use super::*;


impl MtpDecoder {

    /// Selected only by the existing explicit IQ3 integer/native Down policy.
    /// Draft depth remains configured; target batch capacity is separately
    /// admitted. Only predictions consumed by that capacity are generated/countable.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn window_batched<'driver>(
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
}
