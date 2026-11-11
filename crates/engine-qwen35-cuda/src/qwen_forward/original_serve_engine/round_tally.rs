//! Moved out of the parent module by STRA-338.

#[allow(unused_imports)]
use super::*;

/// The produced-token and round counters of one served request, and why it stopped if a round decided that.
struct RoundTally {
    produced: usize,
    rounds: usize,
    stop: Option<ServeStop>,
}

mod original_serve_engine_original_first_draft;
mod original_serve_settings;
#[allow(unused_imports)]
pub(crate) use original_serve_settings::{ServeCallbacks, SpeculativeRequest, serve_request};
mod serve_rounds;
#[allow(unused_imports)]
use serve_rounds::serve_round;
#[allow(unused_imports)]
use serve_rounds::serve_rounds;
#[allow(unused_imports)]
pub(super) use serve_rounds::tr_port;
