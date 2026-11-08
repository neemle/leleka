//! Moved out of the parent module by STRA-338.

#[allow(unused_imports)]
use super::*;

/// The produced-token and round counters of one served request, and why it stopped if a round decided that.
struct RoundTally {
    produced: usize,
    rounds: usize,
    stop: Option<ServeStop>,
}

mod impl_originalfirstdraftengine_for_originalservee_2;
mod impl_originalservesettings;
#[allow(unused_imports)]
pub(crate) use impl_originalservesettings::{ServeCallbacks, SpeculativeRequest, serve_request};
mod serve_rounds_fn;
#[allow(unused_imports)]
use serve_rounds_fn::serve_round;
#[allow(unused_imports)]
use serve_rounds_fn::serve_rounds;
#[allow(unused_imports)]
pub(super) use serve_rounds_fn::tr_port;
