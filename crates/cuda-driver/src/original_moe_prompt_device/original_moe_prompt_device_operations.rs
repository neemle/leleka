//! The files that implement the operations of one type, one responsibility each: new and run, prepare, release, prepare
//! phases.
//! One impl split over these files so that each stays under the line limit.

#[allow(unused_imports)]
use super::*;

mod original_moe_prompt_device_new_run;
mod original_moe_prompt_device_prepare;
mod original_moe_prompt_device_release;
mod prepare_phases;
