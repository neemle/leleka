//! Moved out of the parent module by STRA-338: impl GdnRowPrefix.

#[allow(unused_imports)]
use super::*;

#[path = "gdn_row_prefix/convolution_stages.rs"]
mod convolution_stages;
#[path = "gdn_row_prefix/gdn_row_prefix_fenced_drain.rs"]
mod gdn_row_prefix_fenced_drain;
#[path = "gdn_row_prefix/recurrence_stages.rs"]
mod recurrence_stages;
