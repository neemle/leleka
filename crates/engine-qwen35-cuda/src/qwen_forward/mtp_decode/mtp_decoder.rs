//! Groups the submodules `batched_support`, `batched_window`, `draft_warm_and_window` and 1 more.
//! Split out of `mtp_decode` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

mod batched_support;
mod batched_window;
mod draft_warm_and_window;
mod scalar_window;
