//! Groups the submodules `finite_and_quantize`, `group_projection`, `original_mmq_layer_stage_experts`.
//! Split out of `original_group` to keep its files under the line limit.

use super::{
    BOUNDS, D, DeviceBuffer, Error, FORMATS, FiniteScan, GU, H, HQ, IDENTITY, Layout, MmqFormat, OriginalGroupBank,
    OriginalMmqLayer, OriginalMmqOutput, ProjectSlots, ProjectSpec, QuantizeSlots, QueuedCommand, ROW_IDS, Result,
    STATUS, TMP, WD, WG, WIDTHS, XQ, commands, ffi, format_index, kind, layout,
};

mod finite_and_quantize;
mod group_projection;
mod original_mmq_layer_stage_experts;
