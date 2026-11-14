//! Groups the submodules `native_projection`, `qkv_and_z_projections`, `recurrence_and_output`.
//! Split out of `gdn_native_batch` to keep its files under the line limit.

use super::{
    C, CONV_TILE, Command, DeviceBuffer, Drained, Error, F16, F32, GDN_BATCH_EPSILON, GdnBatchCompletion,
    GdnBatchPrefix, GdnBatchStage, GdnNativeFormat, GemmShape, HISTORY_WORDS, HV, Kernel, N, Result, Role, S,
    STATE_WORDS, STATUS_BYTES, Step, ZV, combine, decode_statuses, ffi, linear, staging,
};

mod native_projection;
mod qkv_and_z_projections;
mod recurrence_and_output;
