//! The methods of `MtpDecoder` that run a window: the batched window (with its plan), the scalar window and the
//! draft warm-up. Separate from `mtp_decode`, which holds the decoder itself.

#[cfg(all(test, target_arch = "x86_64"))]
use super::batch_gpu;
use super::{
    DenseWeightCache, Dimension, DraftHeadOwners, Error, KnownNext, ModelBinding, MoeWeightCache, MtpDecoder, MtpInput,
    MtpSession, MtpVerifiedWindow, MtpWindowError, MtpWindowRequest, MtpWindowSpec, OutputStage, Position,
    PrefillStepProduct, QwenForward, QwenSession, Result, StepSessions, TargetStepProduct, TokenId, VerificationChunk,
    VerificationSource, WindowCaches, WindowOwners, first_seed_reuse_enabled, kv_prefill_host_charge, mtp,
    needed_draft_predictions, reserve, window_limit, window_stage_error,
};

mod batched_window;
mod batched_window_plan;
mod draft_warm_and_window;
mod scalar_window;
