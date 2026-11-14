//! Tests of the MTP runtime pack readers: index parsing, extent and finiteness checks, expert streaming error order,
//! and refusal of symlinked files; submodules hold the cases.

use super::fixtures::*;
use super::*;

const REQUIRED: &[&str] = &[
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

mod expert_stream_error_paths_use;
mod parses_getline_loop_and_skips;
