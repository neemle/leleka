//! PrefixServe: the per-stack prefix cache policy, split into its store, clock and shedding side and the side that
//! plans, parks and imports checkpoints around the prefill and decode phases.

use super::{
    AnyClock, ByteSize, ChunkOutcome, Clock, Consider, Error, PendingTail, PrefixConfig, PrefixDevice, PrefixMatch,
    PrefixServe, PrefixStore, PrefixSummary, Req, Start, Stats, Stopwatch, StoreConfig, TailMode, admission_reading,
    budget, fingerprint, lcp,
};

mod prefix_serve_after_phase_parking;
mod prefix_serve_store_and_shedding;
