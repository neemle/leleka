//! The files that implement the operations of one type, one responsibility each: compose phases, bring-up, close,
//! compose.
//! One impl split over these files so that each stays under the line limit.

#[allow(unused_imports)]
use super::*;

mod compose_phases;
mod ple_batch_queue_bring_up;
mod ple_batch_queue_close;
mod ple_batch_queue_compose;
