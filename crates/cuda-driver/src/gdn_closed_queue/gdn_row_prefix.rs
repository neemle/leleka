//! Groups the submodules `convolution_stages`, `gdn_row_prefix_fenced_drain`, `recurrence_stages`.
//! Split out of `gdn_closed_queue` to keep its files under the line limit.

use super::{
    Admission, Arguments, BETA, CONV, Command, DeviceBuffer, Drained, Error, GATE, GdnConvBuffers, GdnOutNormBuffers,
    GdnQueueStage, GdnRecurrenceBuffers, GdnRowCompletion, GdnRowPrefix, HISTORY_BYTES, OPS, OUT_NORM, Operation, QK,
    QK_BYTES, QKV_BYTES, Result, SLOTS, STATE_BYTES, STATUS_BYTES, STEP, Step, admission, column_row_offset, combine,
    decode_statuses, ffi, qwen_ffi, ranges_layout, staging,
};

#[path = "gdn_row_prefix/convolution_stages.rs"]
mod convolution_stages;
#[path = "gdn_row_prefix/gdn_row_prefix_fenced_drain.rs"]
mod gdn_row_prefix_fenced_drain;
#[path = "gdn_row_prefix/recurrence_stages.rs"]
mod recurrence_stages;
