//! Groups the submodules `fused_stage_binding`, `gdn_fused_prefix_step_norm_drain`.
//! Split out of `gdn_fused_t1` to keep its files under the line limit.

use super::{
    C, Command, DeviceBuffer, Drained, Error, F16, F32, FusedKernel, GDN_FUSED_T1_STATE_BYTES, GdnAbBuffers,
    GdnFusedCompletion, GdnFusedPrefix, GdnFusedStage, GdnStream, HISTORY_WORDS, HV, N_EMBD, Result, Role, S,
    STATE_WORDS, STATUS_BYTES, Step, combine, decode_statuses, ffi, linear, staging, words,
};

mod fused_stage_binding;
mod gdn_fused_prefix_step_norm_drain;
