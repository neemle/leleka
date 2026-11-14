//! The batched GDN prefill prefix: an owned program of kernels, GEMMs and finite scans over a token chunk; the
//! submodules split it into the shared base/projection, the early stages, and the recurrence with its drain.

use super::{
    C, CONV_TILE, Command, DeviceBuffer, Drained, Error, F16, F32, GDN_BATCH_EPSILON, GdnBatchCompletion,
    GdnBatchPrefix, GdnBatchStage, GdnNativeFormat, GemmShape, HISTORY_WORDS, HV, Kernel, N, Result, Role, S,
    STATE_WORDS, STATUS_BYTES, Step, ZV, combine, decode_statuses, ffi, linear, staging,
};

mod native_projection;
mod gdn_batch_input_stages;
mod gdn_batch_recurrence_stages;
