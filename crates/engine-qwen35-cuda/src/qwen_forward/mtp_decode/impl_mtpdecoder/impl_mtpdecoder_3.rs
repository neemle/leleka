//! Moved out of the parent module by STRA-338: impl MtpDecoder (3).

#[allow(unused_imports)]
use super::*;


impl MtpDecoder {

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
