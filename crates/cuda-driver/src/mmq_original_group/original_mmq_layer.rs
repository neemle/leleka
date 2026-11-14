//! Groups the submodules `finite_and_quantize`, `group_projection`, `original_mmq_layer_stage_experts`.
//! Split out of `original_group` to keep its files under the line limit.

use super::{
    BOUNDS, D, DeviceBuffer, Error, FORMATS, FiniteScan, GU, H, HQ, IDENTITY, Layout, MmqFormat, OriginalGroupBank,
    OriginalMmqLayer, OriginalMmqOutput, ProjectSlots, ProjectSpec, QuantizeSlots, QueuedCommand, ROW_IDS, Result,
    STATUS, TMP, WD, WG, WIDTHS, XQ, commands, ffi, format_index, kind, layout,
};

#[path = "original_mmq_layer/finite_and_quantize.rs"]
mod finite_and_quantize;
#[path = "original_mmq_layer/group_projection.rs"]
mod group_projection;
#[path = "original_mmq_layer/original_mmq_layer_stage_experts.rs"]
mod original_mmq_layer_stage_experts;
