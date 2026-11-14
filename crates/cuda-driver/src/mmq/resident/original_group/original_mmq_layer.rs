//! Module root of OriginalMmqLayer, one layer of the original grouped MMQ path: its buffer checks, grouped
//! projection and expert staging live in the three files below.

use super::{
    BOUNDS, D, DeviceBuffer, Error, FORMATS, FiniteScan, GU, H, HQ, IDENTITY, Layout, MmqFormat, OriginalGroupBank,
    OriginalMmqLayer, OriginalMmqOutput, ProjectSlots, ProjectSpec, QuantizeSlots, QueuedCommand, ROW_IDS, Result,
    STATUS, TMP, WD, WG, WIDTHS, XQ, commands, ffi, format_index, kind, layout,
};

mod layer_buffer_checks;
mod group_projection;
mod original_mmq_layer_stage_experts;
