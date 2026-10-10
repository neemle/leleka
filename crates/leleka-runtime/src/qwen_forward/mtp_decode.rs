//! Bounded greedy verification of real draft products. No speculative target input.
#![allow(dead_code)]

use super::{
    contract::{Dimension, Error, Position, Result, TokenId},
    executor::{QwenForward, TargetStepProduct},
    kar_ple_cache::KarPleCache,
    mtp::{self, MtpInput, MtpSession, reserve},
    output::OutputStage,
    session::QwenSession,
};
use super::{dense_weight_cache::DenseWeightCache, moe_weight_cache::MoeWeightCache};
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(crate) struct MtpWindowSpec {
    depth: usize,
    remaining: usize,
    eos: Option<TokenId>,
}
impl MtpWindowSpec {
    pub(crate) fn new(depth: usize, remaining: usize, eos: Option<TokenId>) -> Result<Self> {
        if !(1..=4).contains(&depth) {
            return Err(Error::InvalidDimension);
        }
        if let Some(token) = eos
            && token != TokenId::new(u64::from(token.get()), Dimension::new(248320)?)?
        {
            return Err(Error::InvalidToken);
        }
        Ok(Self {
            depth,
            remaining,
            eos,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpWindowError {
    Cancelled,
    Forward(Error),
}
impl From<Error> for MtpWindowError {
    fn from(error: Error) -> Self {
        Self::Forward(error)
    }
}

pub(crate) struct MtpVerifiedWindow {
    tokens: Vec<TokenId>,
    latest: TargetStepProduct,
    eos: bool,
    draft_steps: usize,
}
impl MtpVerifiedWindow {
    pub(crate) fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }
    /// Actual work count only; no speed or quality estimate is inferred.
    pub(crate) fn draft_steps(&self) -> usize {
        self.draft_steps
    }
    pub(crate) fn into_parts(self) -> (Vec<TokenId>, TargetStepProduct, bool) {
        (self.tokens, self.latest, self.eos)
    }
}

pub(crate) struct MtpDecoder {
    draft: MtpSession,
}
impl MtpDecoder {
    pub(crate) fn new(binding: &ModelBinding) -> Result<Self> {
        Ok(Self {
            draft: MtpSession::new(binding)?,
        })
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window(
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
                mtp::step(binding, target, &mut self.draft, input, output, cache)?;
                if cancelled() {
                    return Err(MtpWindowError::Cancelled);
                }
                let product = QwenForward::step_for_mtp_cached(
                    binding,
                    expected,
                    Position::new(position, Dimension::new(262144)?)?,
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

fn window_limit(position: u64, depth: usize, remaining: usize) -> Result<usize> {
    let next = position.checked_add(1).ok_or(Error::Overflow)?;
    let available = 262144_u64.checked_sub(next).ok_or(Error::InvalidPosition)?;
    let limit = depth
        .min(remaining)
        .min(usize::try_from(available).map_err(|_| Error::Overflow)?);
    if limit == 0 {
        Err(Error::InvalidPosition)
    } else {
        Ok(limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_and_eos_preserve_fixed_domains() {
        let eos = TokenId::new(248044, Dimension::new(248320).unwrap()).unwrap();
        for depth in [1, 2, 3, 4] {
            assert!(MtpWindowSpec::new(depth, 10, Some(eos)).is_ok());
        }
        for depth in [0, 5, usize::MAX] {
            assert!(matches!(
                MtpWindowSpec::new(depth, 10, None),
                Err(Error::InvalidDimension)
            ));
        }
        let foreign = TokenId::new(1, Dimension::new(2).unwrap()).unwrap();
        assert!(matches!(
            MtpWindowSpec::new(1, 10, Some(foreign)),
            Err(Error::InvalidToken)
        ));
    }

    #[test]
    fn window_never_exceeds_remaining_or_last_target_position() {
        assert_eq!(window_limit(0, 4, 9), Ok(4));
        assert_eq!(window_limit(0, 4, 2), Ok(2));
        assert_eq!(window_limit(262140, 4, 9), Ok(3));
        assert_eq!(window_limit(262142, 4, 9), Ok(1));
        assert_eq!(window_limit(262143, 4, 9), Err(Error::InvalidPosition));
        assert_eq!(window_limit(u64::MAX, 4, 9), Err(Error::Overflow));
    }
}
