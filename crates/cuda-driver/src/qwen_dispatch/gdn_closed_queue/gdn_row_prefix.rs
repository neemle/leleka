//! The GDN row prefix: an owned, ordered program of kernel launches and finite scans for one GDN row, built from
//! convolution/recurrence stages and executed by the fenced drain; the submodules split it by program phase.

use super::{
    Admission, Arguments, BETA, CONV, Command, DeviceBuffer, Drained, Error, GATE, GdnConvBuffers, GdnOutNormBuffers,
    GdnQueueStage, GdnRecurrenceBuffers, GdnRowCompletion, GdnRowPrefix, HISTORY_BYTES, OPS, OUT_NORM, Operation, QK,
    QK_BYTES, QKV_BYTES, Result, SLOTS, STATE_BYTES, STATUS_BYTES, STEP, Step, admission, column_row_offset, combine,
    decode_statuses, ffi, qwen_ffi, ranges_layout, staging,
};

mod convolution_stages;
mod gdn_row_prefix_fenced_drain;
mod recurrence_stages;
