//! The rates the page charts, computed on the server from the engine's own counters.
//!
//! Two separate problems live here, and both come from the same mistake the page made first.
//!
//! *A rate that is the last request's.* The engine reports the tokens per second of the generation that
//! finished last, and that figure stays on screen for as long as the engine is idle. A chart of it is flat
//! during a request and holds the old number after it. [`Meter`] instead takes the delta of the engine's own
//! counters between two of its samples and divides by the time between them, so the series moves while the
//! request runs and falls to zero the moment it ends.
//!
//! *A figure read once a second.* A single instantaneous read of board power is the power of the instant it was
//! taken, and a GPU flipping between prefill and decode flips that reading between 400 W and 90 W. [`Gauges`]
//! takes several reads of every figure inside the sampling second and publishes the mean as the value and the
//! highest read as a band, so the chart shows what the second was like rather than one instant of it.
use serde::Serialize;

use super::snapshot::{Phase, Sample};

/// The seconds a rate is measured over: the engine's own clock for the request in flight.
#[derive(Default)]
pub struct Meter {
    /// The request the last rate was measured from: its elapsed seconds and its generated-token count.
    previous: Option<(f64, u64)>,
}

impl Meter {
    /// Observe one engine sample and answer the decode rate it implies, in tokens per second.
    ///
    /// A request that has not been seen twice yet has no delta, so its first sample falls back to the rate the
    /// engine itself measured since the first token. An engine that is idle or prefilling decodes nothing, and
    /// that is drawn as zero rather than as a gap.
    pub fn observe(&mut self, sample: &Sample) -> Option<f64> {
        match sample.phase {
            Phase::Decode => self.decode(sample),
            Phase::Idle => {
                self.previous = None;
                Some(0.0)
            }
            // Prefill: nothing is decoding, and the engine reports no counter for how much of the prompt it has
            // read, so the prefill rate of a running request is a gap rather than a guess.
            Phase::Prefill => {
                self.previous = None;
                Some(0.0)
            }
            // An engine that reports no phase at all reports no rate either.
            Phase::Unknown => {
                self.previous = None;
                None
            }
        }
    }

    fn decode(&mut self, sample: &Sample) -> Option<f64> {
        let (Some(generated), Some(elapsed)) = (sample.live_generated_tokens, sample.live_elapsed_s) else {
            return None;
        };
        let rate = match self.previous {
            Some((before, tokens)) if elapsed > before && generated >= tokens => {
                rate_of(generated - tokens, elapsed - before)
            }
            _ => None,
        };
        self.previous = Some((elapsed, generated));
        rate.or_else(|| engine_live_rate(sample))
    }
}

/// Tokens per second, or nothing when the window is too short to divide by.
fn rate_of(tokens: u64, seconds: f64) -> Option<f64> {
    (seconds > 0.001).then(|| (tokens as f64 / seconds * 10.0).round() / 10.0).filter(|rate| rate.is_finite())
}

/// The rate the engine measured for the request in flight itself, as a fallback for its first sample.
fn engine_live_rate(sample: &Sample) -> Option<f64> {
    rate_of(sample.live_generated_tokens?, sample.live_elapsed_s?)
}

/// One figure over the reads taken inside one sampling second.
#[derive(Default, Clone, Copy)]
struct Gauge {
    sum: f64,
    reads: u32,
    max: f64,
}

impl Gauge {
    fn feed(&mut self, value: f64) {
        self.sum += value;
        self.reads += 1;
        self.max = self.max.max(value);
    }

    fn mean(&self) -> Option<f64> {
        (self.reads > 0).then(|| self.sum / self.reads as f64)
    }

    fn peak(&self) -> Option<f64> {
        (self.reads > 0).then_some(self.max)
    }
}

/// The figures sampled more than once a second. Every one is a reading of a device or of the kernel, so the
/// mean of several reads is the figure and the highest of them is the band around it.
#[derive(Default)]
pub struct Gauges {
    power: Gauge,
    temp: Gauge,
    clock: Gauge,
    util: Gauge,
    mem_util: Gauge,
    pcie_tx: Gauge,
    pcie_rx: Gauge,
    cpu_system: Gauge,
    cpu_cores: Gauge,
}

impl Gauges {
    /// Add one read of the process. A figure the engine did not report adds nothing, so a second of reads in
    /// which the figure was never there stays a gap.
    pub fn feed(&mut self, sample: &Sample) {
        feed(&mut self.power, sample.gpu_power_w);
        feed(&mut self.temp, sample.gpu_temp_c);
        feed(&mut self.clock, sample.gpu_clock_mhz);
        feed(&mut self.util, sample.gpu_util_pct);
        feed(&mut self.mem_util, sample.gpu_mem_util_pct);
        feed(&mut self.pcie_tx, sample.pcie_tx_kib_s);
        feed(&mut self.pcie_rx, sample.pcie_rx_kib_s);
        feed(&mut self.cpu_system, sample.cpu_system_pct);
        feed(&mut self.cpu_cores, sample.cpu_process_cores);
    }

    /// Replace the sample's single-read figures with the mean of the second, and add the highest read.
    pub fn apply(&mut self, sample: &mut Sample) {
        sample.gpu_power_max_w = self.power.peak();
        sample.gpu_power_w = self.power.mean();
        sample.gpu_temp_c = self.temp.mean();
        sample.gpu_clock_mhz = self.clock.mean();
        sample.gpu_util_pct = self.util.mean();
        sample.gpu_mem_util_pct = self.mem_util.mean();
        sample.pcie_tx_kib_s = self.pcie_tx.mean();
        sample.pcie_rx_kib_s = self.pcie_rx.mean();
        sample.cpu_system_pct = self.cpu_system.mean();
        sample.cpu_process_cores = self.cpu_cores.mean();
        *self = Self::default();
    }
}

fn feed(gauge: &mut Gauge, value: Option<f64>) {
    if let Some(value) = value.filter(|value| value.is_finite()) {
        gauge.feed(value);
    }
}

/// A period the engine was busy: from the first request that started to the last that ended, so a run of
/// overlapping requests is one bar and a two-second request is still a bar.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Span {
    pub start_ms: u64,
    /// `None` while the period is still running.
    pub end_ms: Option<u64>,
    pub requests: u64,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status_page::Sample;

    fn decoding(generated: u64, elapsed: Option<f64>) -> Sample {
        Sample {
            phase: Phase::Decode,
            live_generated_tokens: Some(generated),
            live_elapsed_s: elapsed,
            ..Sample::default()
        }
    }

    /// A synthetic engine whose counters advance during one request gives a rate that moves, and zero after it.
    #[test]
    fn the_rate_is_the_delta_of_the_counters_and_zero_after_the_request() {
        let mut meter = Meter::default();
        assert_eq!(meter.observe(&decoding(10, Some(1.0))), Some(10.0), "first sample: the engine's own rate");
        assert_eq!(meter.observe(&decoding(30, Some(2.0))), Some(20.0), "20 tokens over the next second");
        assert_eq!(meter.observe(&decoding(31, Some(3.0))), Some(1.0), "the request slowed down");
        let idle = Sample { phase: Phase::Idle, ..Sample::default() };
        assert_eq!(meter.observe(&idle), Some(0.0), "an idle engine decodes zero, on purpose");
        assert_eq!(meter.observe(&decoding(5, Some(1.0))), Some(5.0), "a new request starts again");
    }

    /// A second of reads gives a mean and a band, and a figure that was never read stays a gap.
    #[test]
    fn several_reads_give_a_mean_and_a_band() {
        let mut gauges = Gauges::default();
        for watts in [400.0, 90.0, 410.0] {
            gauges.feed(&Sample { gpu_power_w: Some(watts), ..Sample::default() });
        }
        let mut out = Sample::default();
        gauges.apply(&mut out);
        assert_eq!(out.gpu_power_w, Some(300.0));
        assert_eq!(out.gpu_power_max_w, Some(410.0));
        assert_eq!(out.gpu_temp_c, None, "never read: a gap, not a zero");
    }
}
