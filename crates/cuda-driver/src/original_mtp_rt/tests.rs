//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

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

#[path = "tests/expert_stream_error_paths_use.rs"]
mod expert_stream_error_paths_use;
#[path = "tests/parses_getline_loop_and_skips.rs"]
mod parses_getline_loop_and_skips;
