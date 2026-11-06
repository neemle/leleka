//! Bounded greedy verification of real draft products. No speculative target input.
#![allow(dead_code)]

use super::{
    contract::{Dimension, Error, Position, Result, TokenId},
    executor::{PrefillStepProduct, QwenForward, TargetStepProduct},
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpWindowError {
    Cancelled,
    Forward(Error),
}

pub(crate) struct MtpVerifiedWindow {
    tokens: Vec<TokenId>,
    latest: TargetStepProduct,
    eos: bool,
    draft_steps: usize,
}

pub(crate) struct MtpDecoder {
    draft: MtpSession,
    // Present only during fresh explicit outer256 prefill; no resume capability.
    kv_prefill: Option<mtp::MtpKvPrefill>,
    kv_prefill_host_charge: usize,
}
#[path = "mtp_decode_chunk.rs"]
mod chunk;
pub(in crate::qwen_forward) use chunk::ReadyMtpChunk;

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

#[cfg(test)]
mod draft_bound_tests {
    use super::*;

    // Pure scheduling proof, not a ModelBinding, Session, or numerical certificate.
    // The literal original loop executes first against independent input storage.
    #[test]
    fn original_first_consumed_prefix_matches_capacity_depth_remaining_and_eos() {
        let vocabulary = Dimension::new(248320).unwrap();
        let original_predictions = [101, 203, 307, 409, 503]
            .map(|id| TokenId::new(id, vocabulary).unwrap());
        let candidate_predictions = [101, 203, 307, 409, 503]
            .map(|id| TokenId::new(id, vocabulary).unwrap());
        let absent_eos = TokenId::new(248044, vocabulary).unwrap();
        for position in [0, 262140, 262142] {
            for depth in 1..=4 {
                for remaining in 1..=6 {
                    let limit = window_limit(position, depth, remaining).unwrap();
                    for capacity in 1..=3.min(limit) {
                        for eos in std::iter::once(None)
                            .chain(std::iter::once(Some(absent_eos)))
                            .chain(original_predictions.into_iter().map(Some))
                        {
                            let mut original = vec![original_predictions[0]];
                            let mut original_steps = 0;
                            if Some(original[0]) != eos {
                                for prediction in &original_predictions[1..limit + 1] {
                                    if original.last().copied() == eos {
                                        break;
                                    }
                                    original.push(*prediction);
                                    original_steps += 1;
                                }
                            }
                            let original_rows = if Some(original[0]) == eos {
                                0
                            } else {
                                capacity.min(limit).min(original.len())
                            };
                            let original_consumed = &original[..original_rows];

                            let mut candidate = vec![candidate_predictions[0]];
                            let mut candidate_steps = 0;
                            let needed = needed_draft_predictions(capacity, limit).unwrap();
                            if Some(candidate[0]) != eos {
                                for prediction in &candidate_predictions[1..needed + 1] {
                                    if candidate.last().copied() == eos {
                                        break;
                                    }
                                    candidate.push(*prediction);
                                    candidate_steps += 1;
                                }
                            }
                            let candidate_rows = if Some(candidate[0]) == eos {
                                0
                            } else {
                                capacity.min(limit).min(candidate.len())
                            };
                            assert_eq!(&candidate[..candidate_rows], original_consumed);
                            assert_eq!(candidate_steps, candidate.len() - 1);
                            assert!(candidate_steps <= needed);
                            assert!(candidate_steps <= original_steps);
                            if candidate_rows == 0 {
                                assert_eq!(candidate_steps, 0);
                            } else {
                                assert_eq!(candidate.last().copied() == eos,
                                    original_consumed.last().copied() == eos);
                            }
                        }
                    }
                }
            }
        }
        // Existing early returns handle remaining=0 and seed-EOS. A zero-slot
        // admission to this bound is refused instead of subtracting blindly.
        assert_eq!(needed_draft_predictions(0, 4), Err(Error::Overflow));
        assert_eq!(needed_draft_predictions(3, 0), Err(Error::Overflow));
        assert_eq!(needed_draft_predictions(3, 1), Ok(0));
    }
}

#[cfg(test)]
mod batched_caller_tests {
    use super::*;
    #[test]
    fn callback_cancel_is_distinct_and_never_masks_numeric_or_transport_failure() {
        let refusal = Error::Unsupported(super::super::contract::Stage::Executor);
        assert_eq!(window_stage_error(refusal, true), MtpWindowError::Cancelled);
        assert_eq!(window_stage_error(refusal, false), MtpWindowError::Forward(refusal));
        for error in [Error::CudaExecution, Error::NonFinite, Error::IdentityMismatch] {
            assert_eq!(window_stage_error(error, true), MtpWindowError::Forward(error));
        }
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "mtp_decoder_batch_gpu.rs"]
pub(in crate::qwen_forward) mod batch_gpu;

mod impl_mtpwindowspec;
#[allow(unused_imports)]
use impl_mtpwindowspec::kv_prefill_host_charge;
mod impl_mtpdecoder;
mod first_seed_reuse_enabled_fn;
#[allow(unused_imports)]
use first_seed_reuse_enabled_fn::first_seed_reuse_enabled;
#[allow(unused_imports)]
use first_seed_reuse_enabled_fn::needed_draft_predictions;
#[allow(unused_imports)]
use first_seed_reuse_enabled_fn::window_limit;
#[allow(unused_imports)]
use first_seed_reuse_enabled_fn::window_stage_error;
