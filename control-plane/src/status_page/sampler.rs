//! The sampler: several reads a second, one sample a second, and the figures that are slower than that on
//! their own cadence.
//!
//! The page never asks for anything: the server is the one that speaks. A tick that a slow sample overruns is
//! skipped rather than queued, so the interval cannot drift after a stall.
//!
//! Each second the process is read [`READS_PER_SECOND`] times. The mean of those reads is the sample and the
//! highest of them is its band, because one instantaneous read of board power is the power of the instant it
//! was taken and a GPU flipping between prefill and decode flips that reading by hundreds of watts. The rates
//! are not read at all: they are the delta of the engine's own counters between two of its samples, which is
//! what lets them move while a request is running instead of holding the last finished request's figure.
use std::time::Duration;

use tokio::time::MissedTickBehavior;

use super::{
    machine,
    rates::{Gauges, Meter},
    ring::{CORE_STEP_SECS, SAMPLE_SECS},
    snapshot::{self, Phase, Sample},
};
use crate::app::AppState;

/// Reads of every figure inside one sampling second.
pub const READS_PER_SECOND: usize = 5;
/// The pause between those reads: five of them fit inside the second with room for the sample to be sent.
const READ_PAUSE: Duration = Duration::from_millis(150);
/// How often the disk is walked. Never every second, and never on the async runtime.
pub const DISK_SECS: u64 = 60;

/// Take a sample every second, and push every request that finished since the last tick.
pub async fn run(state: AppState) {
    let mut ticks = tokio::time::interval(Duration::from_secs(SAMPLE_SECS));
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut stopped = state.services.stats.stopped();
    let mut rows_seen = state.services.request_metrics.rows().newest();
    let mut meter = Meter::default();
    let mut generating = false;
    let slow = tokio::spawn(slow_run(state.clone()));
    loop {
        tokio::select! {
            _ = ticks.tick() => {}
            _ = stopped.changed() => break,
        }
        let sample = take(&state, &mut meter).await;
        if sample.generating != generating {
            generating = sample.generating;
            state.services.stats.note_generating(generating, sample.at_ms);
        }
        state.services.stats.publish(&sample);
        rows_seen = publish_rows(&state, rows_seen);
    }
    slow.abort();
}

/// One second of the process: several reads, their mean and their peak, and the rates between two engine samples.
async fn take(state: &AppState, meter: &mut Meter) -> Sample {
    let mut gauges = Gauges::default();
    let mut last = Sample::default();
    for read in 0..READS_PER_SECOND {
        if read > 0 {
            tokio::time::sleep(READ_PAUSE).await;
        }
        last = snapshot::sample(state).await;
        gauges.feed(&last);
    }
    gauges.apply(&mut last);
    last.decode_tps = meter.observe(&last);
    last.prefill_tps = prefill_rate(&last);
    last.busy_pct = state.services.stats.busy_percent(last.at_ms);
    let (reuse_min, requests_min) = state.services.stats.minute_of_requests(last.at_ms);
    last.reuse_rate_min = reuse_min;
    last.requests_min = Some(requests_min);
    last
}

/// The prefill rate of the request in flight. The engine folds the prompt into its prefill counters when the
/// request ends and reports no counter for the part of the prompt it has read so far, so a running prefill has
/// no rate to show and the page draws a gap; an engine that is decoding or idle is not prefilling, and that is
/// zero drawn on purpose.
fn prefill_rate(sample: &Sample) -> Option<f64> {
    match sample.phase {
        Phase::Decode | Phase::Idle => Some(0.0),
        Phase::Prefill | Phase::Unknown => None,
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

/// The figures that are slower than a second: the per-core heat strip and the disk by category. Both read the
/// operating system, so both run on a blocking thread and never on the async runtime.
async fn slow_run(state: AppState) {
    let stats = state.services.stats.clone();
    let mut stopped = stats.stopped();
    let mut cores = tokio::time::interval(Duration::from_secs(CORE_STEP_SECS));
    cores.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut disk = tokio::time::interval(Duration::from_secs(DISK_SECS));
    disk.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut core_reading = machine::CoreLoad::default();
    loop {
        tokio::select! {
            _ = cores.tick() => {
                let at_ms = now_ms(&state);
                let (load, kept) = blocking(move || (core_reading.observe(), core_reading)).await;
                core_reading = kept;
                if let Some(load) = load {
                    stats.publish_cores(at_ms, &load);
                }
            }
            _ = disk.tick() => {
                let at_ms = now_ms(&state);
                let walked = blocking(move || machine::disk(at_ms)).await;
                stats.publish_disk(&walked);
            }
            _ = stopped.changed() => break,
        }
    }
}

/// Run one host read on the blocking pool: it touches `/proc` or a Win32 call, and the async runtime is not
/// the place for either. A blocking task that panics answers with the default, which is "nothing was read".
async fn blocking<T>(work: impl FnOnce() -> T + Send + 'static) -> T
where
    T: Default + Send + 'static,
{
    tokio::task::spawn_blocking(work).await.unwrap_or_default()
}

fn now_ms(state: &AppState) -> u64 {
    state.services.clock.unix_time().as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A second in which a figure was never read stays a gap, and an engine that is idle is a zero drawn on
    /// purpose. The two must never be confused: the first is "no measurement", the second is a measurement.
    #[test]
    fn a_figure_never_read_is_a_gap_and_an_idle_engine_is_a_zero() {
        let idle = Sample { phase: Phase::Idle, ..Sample::default() };
        let mut gauges = Gauges::default();
        let mut out = idle;
        gauges.apply(&mut out);
        assert_eq!(out.gpu_power_w, None, "no read: no figure");
        assert_eq!(out.gpu_power_max_w, None);
        assert_eq!(prefill_rate(&idle), Some(0.0), "an idle engine prefills zero, on purpose");
    }

    /// A running prefill has no rate to show until the engine counts the prompt tokens it has read: the page
    /// draws a gap and says so rather than inventing a ramp.
    #[test]
    fn a_running_prefill_has_no_rate_until_the_engine_counts_its_progress() {
        let prefilling = Sample { phase: Phase::Prefill, ..Sample::default() };
        assert_eq!(prefill_rate(&prefilling), None);
        let decoding = Sample { phase: Phase::Decode, ..Sample::default() };
        assert_eq!(prefill_rate(&decoding), Some(0.0), "decoding is not prefilling");
        let silent = Sample { phase: Phase::Unknown, ..Sample::default() };
        assert_eq!(prefill_rate(&silent), None, "an engine that reports no phase reports no rate");
    }
}
