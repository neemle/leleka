//! Groups the submodules `gdn_prompt_run_buffer_binder`, `original_gdn_prompt_device_admit_open`, `original_gdn_prom...
//! Split out of `prompt_device` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "original_gdn_prompt_device/gdn_prompt_run_buffer_binder.rs"]
mod gdn_prompt_run_buffer_binder;
#[path = "original_gdn_prompt_device/original_gdn_prompt_device_admit_open.rs"]
mod original_gdn_prompt_device_admit_open;
#[path = "original_gdn_prompt_device/original_gdn_prompt_device_close.rs"]
mod original_gdn_prompt_device_close;
#[path = "original_gdn_prompt_device/original_gdn_prompt_device_drain.rs"]
mod original_gdn_prompt_device_drain;
#[path = "original_gdn_prompt_device/prompt_block_produce.rs"]
mod prompt_block_produce;
#[path = "original_gdn_prompt_device/prompt_command_list.rs"]
mod prompt_command_list;
#[path = "original_gdn_prompt_device/prompt_tensor_core_scan.rs"]
mod prompt_tensor_core_scan;
#[allow(unused_imports)]
use gdn_prompt_run_buffer_binder::{Binder, Carve, Carved, Handles, Phase};
pub(super) use prompt_tensor_core_scan::TensorCoreState;
