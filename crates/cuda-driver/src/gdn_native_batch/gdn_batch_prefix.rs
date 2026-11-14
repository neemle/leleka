//! Groups the submodules `native_projection`, `qkv_and_z_projections`, `recurrence_and_output`.
//! Split out of `gdn_native_batch` to keep its files under the line limit.

use super::{
    C, CONV_TILE, Command, DeviceBuffer, Drained, Error, F16, F32, GDN_BATCH_EPSILON, GdnBatchCompletion,
    GdnBatchPrefix, GdnBatchStage, GdnNativeFormat, GemmShape, HISTORY_WORDS, HV, Kernel, N, Result, Role, S,
    STATE_WORDS, STATUS_BYTES, Step, ZV, combine, decode_statuses, ffi, linear, staging,
};

#[path = "gdn_batch_prefix/native_projection.rs"]
mod native_projection;
#[path = "gdn_batch_prefix/qkv_and_z_projections.rs"]
mod qkv_and_z_projections;
#[path = "gdn_batch_prefix/recurrence_and_output.rs"]
mod recurrence_and_output;
