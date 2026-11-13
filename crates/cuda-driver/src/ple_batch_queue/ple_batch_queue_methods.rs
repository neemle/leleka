//! Groups the submodules `compose_phases`, `ple_batch_queue_bring_up`, `ple_batch_queue_close` and 1 more.
//! Split out of `ple_batch_queue` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

mod compose_phases;
mod ple_batch_queue_bring_up;
mod ple_batch_queue_close;
mod ple_batch_queue_compose;
