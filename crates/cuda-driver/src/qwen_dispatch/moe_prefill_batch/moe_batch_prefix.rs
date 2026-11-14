//! The MoE batch prefix: an owned program of router, shared-expert and optional combine stages over a token window;
//! the submodules split it into router/binding base, shared-expert projections, and the combine plus drain.

use super::{
    Command, Context, DeviceBuffer, Drained, EXPERTS, Error, F16, F32, FF, GdnNativeFormat, GemmShape,
    MoeBatchCompletion, MoeBatchPrefix, MoeBatchStage, MoeCombineInputs, MoeKernel, MoeRouteBatch, N, Result, Role,
    SELECTED, SLOT_BYTES, STATUS_BYTES, Step, check_slot_map, combine, decode_statuses, ffi, format_index, linear,
    staging, words,
};

mod combine_stage;
mod moe_batch_prefix_router_pack;
mod shared_expert_projections;
