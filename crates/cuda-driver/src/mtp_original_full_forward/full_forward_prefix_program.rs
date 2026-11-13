//! Groups the submodules `full_forward_program_alias_checks`, `original_mtp_full_forward`.
//! Split out of `full_forward` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "full_forward_prefix_program/full_forward_program_alias_checks.rs"]
mod full_forward_program_alias_checks;
#[path = "full_forward_prefix_program/original_mtp_full_forward.rs"]
mod original_mtp_full_forward;
