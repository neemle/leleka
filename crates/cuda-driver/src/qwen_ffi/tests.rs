//! Unit tests of `qwen_ffi`.

use super::*;

#[path = "tests/full_s2_expert_scalar.rs"]
mod full_s2_expert_scalar;
#[path = "tests/moe_fixed_pointer_abi_extents.rs"]
mod moe_fixed_pointer_abi_extents;
#[path = "tests/mtp_new_qualified_assets.rs"]
mod mtp_new_qualified_assets;
#[path = "tests/qsa_new_literal_abi_scalar.rs"]
mod qsa_new_literal_abi_scalar;
