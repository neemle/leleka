//! Groups the submodules `prefix_serve_after_phase_parking`, `prefix_serve_store_and_shedding`.
//! Split out of `prefix` to keep its files under the line limit.

use super::{
    AnyClock, ByteSize, ChunkOutcome, Clock, Consider, Error, PendingTail, PrefixConfig, PrefixDevice, PrefixMatch,
    PrefixServe, PrefixStore, PrefixSummary, Req, Start, Stats, Stopwatch, StoreConfig, TailMode, admission_reading,
    budget, fingerprint, lcp,
};

#[path = "prefix_serve/prefix_serve_after_phase_parking.rs"]
mod prefix_serve_after_phase_parking;
#[path = "prefix_serve/prefix_serve_store_and_shedding.rs"]
mod prefix_serve_store_and_shedding;
