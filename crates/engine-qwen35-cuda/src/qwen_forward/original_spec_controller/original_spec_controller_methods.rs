//! Moved out of the parent module by STRA-338: impl OriginalSpecController.

#[allow(unused_imports)]
use super::*;

mod commit_parts;
mod verify_parts;
use verify_parts::{Round, window_inputs};
mod original_spec_controller_start_request;
mod original_spec_controller_verify_commit;
