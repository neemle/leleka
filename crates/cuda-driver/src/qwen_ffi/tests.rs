//! Host tests of the Qwen FFI layer: layouts, ABI sizes, pointer order, receipts and the qualified assets.
//! Submodules are grouped by operation family (full S2, MoE, MTP, QSA).

use super::*;

mod full_s2_expert_scalar;
mod moe_fixed_pointer_abi_extents;
mod mtp_new_qualified_assets;
mod qsa_new_literal_abi_scalar;
