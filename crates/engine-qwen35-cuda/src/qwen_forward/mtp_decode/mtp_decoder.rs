//! The methods of `MtpDecoder` that run a window: the batched window (with its plan), the scalar window and the
//! draft warm-up. Separate from `mtp_decode`, which holds the decoder itself.

use super::{
    DenseWeightCache, Dimension, DraftHeadOwners, Error, KarPleCache, KnownNext, ModelBinding, MoeWeightCache,
    MtpDecoder, MtpInput, MtpSession, MtpVerifiedWindow, MtpWindowError, MtpWindowRequest, MtpWindowSpec, OutputStage,
    Position, PrefillStepProduct, QwenForward, QwenSession, ReadyMtpChunk, Result, StepSessions, TargetStepProduct,
    TokenId, VerificationChunk, VerificationSource, WindowCaches, WindowOwners, first_seed_reuse_enabled,
    kv_prefill_host_charge, mtp, needed_draft_predictions, reserve, window_limit, window_stage_error,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::batch_gpu;

mod batched_window_plan;
mod batched_window;
mod draft_warm_and_window;
mod scalar_window;
