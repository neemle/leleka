//! Moved out of the parent module by STRA-338: impl GrMicrobatchRead.

#[allow(unused_imports)]
use super::*;

#[path = "gr_microbatch_read/gr_microbatch_read_inject.rs"]
mod gr_microbatch_read_inject;
#[path = "gr_microbatch_read/gr_microbatch_read_open.rs"]
mod gr_microbatch_read_open;
#[path = "gr_microbatch_read/micro_stage_launch.rs"]
mod micro_stage_launch;
