//! Explicit public-evaluation owner only. No logging, RPC, or normal-serving observer.
use leleka_obs::time::{Clock, SystemClock};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// Per-request private evaluation callback. It receives real framed IDs, so the
/// operator must supply only public evaluation traffic to the observed actor.
pub type EvaluationObserver =
    Arc<dyn Fn(Result<EvaluationMeasurement, MeasurementFailure>) -> Result<(), ()> + Send + Sync>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeasurementFailure {
    Bounds,
    Allocation,
    Incomplete,
    CounterRewind,
}
#[derive(Clone, Copy, Debug)]
pub struct CacheCounts {
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_source_bytes: u64,
    pub expert_upload_bytes: u64,
    pub expert_eviction_bytes: u64,
    pub dense_hits: u64,
    pub dense_source_bytes: u64,
    pub dense_upload_bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct WindowWitness {
    pub draft_steps: usize,
    /// Contains the authoritative anchor followed by matched non-EOS drafts.
    pub verified_ids: [u32; 4],
    pub verified_count: usize,
    /// EOS is authoritative target prediction and is excluded from verified_ids.
    pub authoritative_eos: bool,
    pub accepted_non_eos_drafts: usize,
}
#[derive(Debug)]
pub struct EvaluationMeasurement {
    pub input_token_ids: Vec<u32>,
    pub output_token_ids: Vec<u32>,
    pub retained_prefix_tokens: usize,
    /// Actual owner wall clock: generation start through final prompt head.
    pub prefill: Duration,
    /// Final prompt head through decode/UTF8/Usage production completion.
    pub decode: Duration,
    pub windows: Vec<WindowWitness>,
    pub cache_before: CacheCounts,
    pub cache_after: CacheCounts,
    pub completed: bool,
    pub stopped: bool,
    pub terminal_published: bool,
}
pub(super) struct Recorder<C: Clock = SystemClock> {
    input: Vec<u32>,
    output: Vec<u32>,
    windows: Vec<WindowWitness>,
    clock: C,
    start: Instant,
    prefill: Option<Duration>,
    decode: Option<Duration>,
    retained: usize,
    max: usize,
    failed: Option<MeasurementFailure>,
}
impl Recorder {
    #[cfg(test)]
    pub(super) fn new(input: &[u32], max: u32) -> Self {
        Self::with_clock(input, max, SystemClock)
    }
}
impl<C: Clock> Recorder<C> {
    /// A recorder whose prefill and decode durations are measured on `clock`.
    pub(super) fn with_clock(input: &[u32], max: u32, clock: C) -> Self {
        let mut this = Self {
            input: Vec::new(),
            output: Vec::new(),
            windows: Vec::new(),
            start: clock.now(),
            clock,
            prefill: None,
            decode: None,
            retained: 0,
            max: max as usize,
            failed: None,
        };
        if input.len() > 262144 || max > 4096 {
            this.failed = Some(MeasurementFailure::Bounds);
            return this;
        }
        if this.input.try_reserve_exact(input.len()).is_err()
            || this.output.try_reserve_exact(max as usize).is_err()
            || this.windows.try_reserve_exact(max as usize).is_err()
        {
            this.failed = Some(MeasurementFailure::Allocation);
            return this;
        }
        this.input.extend_from_slice(input);
        this
    }
    #[cfg(test)]
    pub(super) fn diagnostic_progress(&self) -> (&[u32], usize, bool) {
        (&self.output, self.windows.len(), self.prefill.is_some())
    }
    pub(super) fn retained(&mut self, n: usize) {
        if n > self.input.len() { self.failed = Some(MeasurementFailure::Bounds) } else { self.retained = n }
    }
    pub(super) fn prefilled(&mut self) {
        if self.prefill.replace(self.clock.since(self.start)).is_some() {
            self.failed = Some(MeasurementFailure::Incomplete)
        }
    }
    pub(super) fn token(&mut self, id: u32) {
        if self.failed.is_none() {
            if id >= 248320 || self.output.len() >= self.max {
                self.failed = Some(MeasurementFailure::Bounds)
            } else {
                self.output.push(id)
            }
        }
    }
    pub(super) fn window(&mut self, draft_steps: usize, ids: &[u32], eos: bool) {
        if self.failed.is_some() {
            return;
        }
        // Verifier never accepts EOS into tokens: it checks authoritative EOS
        // before matching candidates. The first token is the target anchor.
        if ids.len() > 4
            || draft_steps > 4
            || ids.len().saturating_sub(1) > draft_steps
            || ids.iter().any(|id| *id >= 248320)
            || self.windows.len() >= self.max
        {
            self.failed = Some(MeasurementFailure::Bounds);
            return;
        }
        let mut verified_ids = [0; 4];
        verified_ids[..ids.len()].copy_from_slice(ids);
        self.windows.push(WindowWitness {
            draft_steps,
            verified_ids,
            verified_count: ids.len(),
            authoritative_eos: eos,
            accepted_non_eos_drafts: ids.len().saturating_sub(1),
        });
    }
    pub(super) fn decoded(&mut self) {
        self.decode = self.prefill.and_then(|p| self.clock.since(self.start).checked_sub(p));
    }
    /// The prefill and decode times of a recorder that saw no failure and whose usage matches what it recorded.
    fn completed_times(&self, usage: Option<(u64, u64, u64)>) -> Result<(Duration, Duration), MeasurementFailure> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let prefill = self.prefill.ok_or(MeasurementFailure::Incomplete)?;
        let decode = self.decode.ok_or(MeasurementFailure::Incomplete)?;
        if usage != Some((self.input.len() as u64, self.output.len() as u64, self.retained as u64)) {
            return Err(MeasurementFailure::Incomplete);
        }
        Ok((prefill, decode))
    }
    pub(super) fn finish(
        self,
        caches: CacheSpan,
        ending: RequestEnding,
        usage: Option<(u64, u64, u64)>,
    ) -> Result<EvaluationMeasurement, MeasurementFailure> {
        let CacheSpan { before, after } = caches;
        let RequestEnding { is_completed: completed, is_stopped: stopped, is_terminal_published: published } = ending;
        let (prefill, decode) = self.completed_times(usage)?;
        let a = counters(&before);
        let b = counters(&after);
        if a.iter().zip(b).any(|(a, b)| b < *a) {
            return Err(MeasurementFailure::CounterRewind);
        }
        Ok(EvaluationMeasurement {
            input_token_ids: self.input,
            output_token_ids: self.output,
            retained_prefix_tokens: self.retained,
            prefill,
            decode,
            windows: self.windows,
            cache_before: before,
            cache_after: after,
            completed,
            stopped,
            terminal_published: published,
        })
    }
}
/// The cache counters at the start and at the end of one request.
#[derive(Clone, Copy)]
pub(super) struct CacheSpan {
    pub(super) before: CacheCounts,
    pub(super) after: CacheCounts,
}
/// How a request ended: whether it completed, whether it ended with a Stop, whether its terminal was published.
#[derive(Clone, Copy)]
pub(super) struct RequestEnding {
    pub(super) is_completed: bool,
    pub(super) is_stopped: bool,
    pub(super) is_terminal_published: bool,
}
fn counters(counts: &CacheCounts) -> [u64; 8] {
    [
        counts.expert_hits,
        counts.expert_misses,
        counts.expert_source_bytes,
        counts.expert_upload_bytes,
        counts.expert_eviction_bytes,
        counts.dense_hits,
        counts.dense_source_bytes,
        counts.dense_upload_bytes,
    ]
}
pub(super) fn notify(observer: &EvaluationObserver, result: Result<EvaluationMeasurement, MeasurementFailure>) -> bool {
    // Callback failure cannot unwind or replace the actor's actual terminal.
    matches!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer(result))), Ok(Ok(())))
}
