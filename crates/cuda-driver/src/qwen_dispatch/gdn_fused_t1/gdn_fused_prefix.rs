//! The fused GDN T1 prefix: one owned program of fused kernels and finite scans for a single token step; the
//! submodules split it into the binding/early stages and the step-norm stage with its fenced drain.

use super::{
    C, CandidateWords, Command, DeviceBuffer, Drained, Error, F16, F32, FusedKernel, GDN_FUSED_T1_STATE_BYTES,
    GdnAbBuffers, GdnFusedCompletion, GdnFusedPrefix, GdnFusedStage, GdnStream, HISTORY_WORDS, HV, N_EMBD, Result,
    Role, S, STATE_WORDS, STATUS_BYTES, Step, combine, decode_statuses, ffi, linear, staging, words,
};

mod fused_stage_binding;
mod gdn_fused_prefix_step_norm_drain;
