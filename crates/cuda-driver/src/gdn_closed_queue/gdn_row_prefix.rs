//! Groups the submodules `convolution_stages`, `gdn_row_prefix_fenced_drain`, `recurrence_stages`.
//! Split out of `gdn_closed_queue` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "gdn_row_prefix/convolution_stages.rs"]
mod convolution_stages;
#[path = "gdn_row_prefix/gdn_row_prefix_fenced_drain.rs"]
mod gdn_row_prefix_fenced_drain;
#[path = "gdn_row_prefix/recurrence_stages.rs"]
mod recurrence_stages;
