//! The sampler: one sample of the process a second, kept in the ring and pushed to whoever is watching.
//!
//! The page never asks for anything: the server is the one that speaks. A tick that a slow sample overruns is
//! skipped rather than queued, so the interval cannot drift after a stall.
use std::time::Duration;

use tokio::time::MissedTickBehavior;

use super::{ring::SAMPLE_SECS, snapshot};
use crate::app::AppState;

/// Take a sample every second, and push every request that finished since the last tick.
pub async fn run(state: AppState) {
    let mut ticks = tokio::time::interval(Duration::from_secs(SAMPLE_SECS));
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut stopped = state.services.stats.stopped();
    let mut rows_seen = state.services.request_metrics.rows().newest();
    loop {
        tokio::select! {
            _ = ticks.tick() => {}
            _ = stopped.changed() => break,
        }
        state.services.stats.publish(&snapshot::sample(&state).await);
        rows_seen = publish_rows(&state, rows_seen);
    }
}

/// Show the requests that ended since sequence `seen`; the newest sequence number, for the next tick.
fn publish_rows(state: &AppState, seen: u64) -> u64 {
    let rows = state.services.request_metrics.rows();
    for row in rows.since(seen) {
        state.services.stats.publish_request(&row);
    }
    rows.newest()
}
