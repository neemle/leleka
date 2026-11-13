//! Groups the submodules `construction_and_parking`, `prompt_executor_forward_and_close`, `prompt_executor_retire_ow...
//! Split out of `original_prompt` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "original_prompt_executor/construction_and_parking.rs"]
mod construction_and_parking;
#[path = "original_prompt_executor/prompt_executor_forward_and_close.rs"]
mod prompt_executor_forward_and_close;
#[path = "original_prompt_executor/prompt_executor_retire_owners.rs"]
mod prompt_executor_retire_owners;
