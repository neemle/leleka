//! Payload-free engine telemetry, scoped to one control-plane process.
use std::{
    collections::VecDeque,
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use leleka_obs::time::{Clock as _, SystemClock};
use serde::Serialize;
use serde_json::{Value, json};

use crate::wire::{Done, Finish};

/// How many finished generations `GET /metrics` keeps (the Python service keeps 500 too).
pub const HISTORY_KEPT: usize = 500;

/// One settled generation, as the Python service's `Service.history` entry (`GET /metrics` `requests`).
#[derive(Clone, Debug)]
struct Finished {
    /// Start, seconds since the epoch.
    time: f64,
    duration_s: f64,
    /// `stop`, `length`, `cancel`, `disconnect` or `error` (the attempt ended without a DONE).
    finish: &'static str,
    prompt_tokens: Option<u64>,
    reused: Option<u64>,
    output_tokens: Option<u64>,
    prompt_ms: Option<f64>,
    decode_ms: Option<f64>,
    expert_hits: Option<u64>,
    expert_lookups: Option<u64>,
    drafts_offered: Option<u64>,
    drafts_accepted: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Totals {
    requests: u64,
    prompt_tokens: u64,
    reused: u64,
    output_tokens: u64,
    prompt_ms: f64,
    decode_ms: f64,
    drafts_offered: u64,
    drafts_accepted: u64,
}

struct Inner {
    kept: VecDeque<Finished>,
    totals: Totals,
}

/// The last finished generations and the totals since the process started: the `requests`, `requests_kept` and `totals`
/// of `GET /metrics`. Payload-free (counts and timings only). One per process: the worker status is `Copy`, so it holds
/// a `&'static` handle, leaked once by [`History::leak`].
pub struct History {
    since: SystemTime,
    inner: Mutex<Inner>,
}

fn unix_seconds(at: SystemTime) -> f64 {
    at.duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

impl History {
    pub fn leak() -> &'static History {
        Box::leak(Box::new(History {
            since: SystemTime::now(),
            inner: Mutex::new(Inner {
                kept: VecDeque::new(),
                totals: Totals::default(),
            }),
        }))
    }

    fn record(&self, entry: Finished) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let totals = &mut inner.totals;
        totals.requests = totals.requests.saturating_add(1);
        totals.prompt_tokens = totals
            .prompt_tokens
            .saturating_add(entry.prompt_tokens.unwrap_or(0));
        totals.reused = totals.reused.saturating_add(entry.reused.unwrap_or(0));
        totals.output_tokens = totals
            .output_tokens
            .saturating_add(entry.output_tokens.unwrap_or(0));
        totals.prompt_ms = (totals.prompt_ms + entry.prompt_ms.unwrap_or(0.0)).min(f64::MAX);
        totals.decode_ms = (totals.decode_ms + entry.decode_ms.unwrap_or(0.0)).min(f64::MAX);
        totals.drafts_offered = totals
            .drafts_offered
            .saturating_add(entry.drafts_offered.unwrap_or(0));
        totals.drafts_accepted = totals
            .drafts_accepted
            .saturating_add(entry.drafts_accepted.unwrap_or(0));
        if inner.kept.len() == HISTORY_KEPT {
            inner.kept.pop_front();
        }
        inner.kept.push_back(entry);
    }

    /// Number of generations kept.
    pub fn kept(&self) -> usize {
        self.inner.lock().map_or(0, |inner| inner.kept.len())
    }

    /// Newest first, at most `limit` (`None`: all). The members are the Python service's, with `null` where the engine
    /// did not say (`reused`, `hit_rate`, the draft counters, the timings of a failed attempt).
    pub fn requests(&self, limit: Option<usize>) -> Vec<Value> {
        let Ok(inner) = self.inner.lock() else {
            return Vec::new();
        };
        inner
            .kept
            .iter()
            .rev()
            .take(limit.unwrap_or(usize::MAX))
            .map(|entry| {
                let rate = match (entry.output_tokens, entry.decode_ms) {
                    (Some(tokens), Some(ms)) if tokens > 0 && ms > 0.0 => token_rate(tokens, ms).map(|r| round(r, 1)),
                    _ => None,
                };
                let hit_rate = match (entry.expert_hits, entry.expert_lookups) {
                    (Some(hits), Some(lookups)) if lookups > 0 => Some(round(hits as f64 / lookups as f64, 3)),
                    _ => None,
                };
                json!({
                    "time": round(entry.time, 3), "duration_s": round(entry.duration_s, 1), "finish": entry.finish,
                    "prompt_tokens": entry.prompt_tokens, "reused": entry.reused, "output_tokens": entry.output_tokens,
                    "engine_generated": entry.output_tokens, "prompt_ms": entry.prompt_ms, "decode_ms": entry.decode_ms,
                    "decode_tok_s": rate, "hit_rate": hit_rate,
                    "drafts_offered": entry.drafts_offered, "drafts_accepted": entry.drafts_accepted,
                })
            })
            .collect()
    }

    /// The Python service's `totals`: since the process started, summed over every settled generation.
    pub fn totals(&self) -> Value {
        let totals = self
            .inner
            .lock()
            .map(|inner| inner.totals)
            .unwrap_or_default();
        json!({
            "since": round(unix_seconds(self.since), 3), "requests": totals.requests,
            "prompt_tokens": totals.prompt_tokens,
            "reused": totals.reused, "output_tokens": totals.output_tokens,
            "prompt_ms": round(totals.prompt_ms, 1), "decode_ms": round(totals.decode_ms, 1),
            "drafts_offered": totals.drafts_offered, "drafts_accepted": totals.drafts_accepted,
        })
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct GenerationMetrics {
    /// Where settled generations are listed for `GET /metrics`; `None` in a bare status (nothing is listed then).
    #[serde(skip)]
    pub history: Option<&'static History>,
    #[serde(skip)]
    started_wall: Option<SystemTime>,
    #[serde(skip)]
    pub active_since: Option<Instant>,
    pub started: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed_or_interrupted: u64,
    pub done_generated_tokens: u64,
    pub done_prompt_tokens: u64,
    pub done_decode_ms: f64,
    pub done_prefill_ms: f64,
    pub last_done: Option<GenerationSummary>,
}

#[derive(Clone, Copy, Serialize)]
pub struct GenerationSummary {
    pub generated_tokens: u64,
    pub prompt_tokens: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tokens_per_second: Option<f64>,
    pub finish: &'static str,
    pub reused_tokens: Option<u64>,
    pub drafts_accepted: Option<u64>,
    pub drafts_offered: Option<u64>,
    pub expert_hits: Option<u64>,
    pub expert_lookups: Option<u64>,
}

pub fn token_rate(tokens: u64, milliseconds: f64) -> Option<f64> {
    let rate = tokens as f64 / milliseconds * 1000.0;
    (milliseconds > 0.0 && rate.is_finite()).then_some(rate)
}

/// The name a finished generation is counted and reported under.
fn finish_name(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop => "stop",
        Finish::Length => "length",
        Finish::Cancel => "cancel",
    }
}

/// What the status endpoint reports about the last finished generation.
fn summary_of(done: &Done) -> GenerationSummary {
    GenerationSummary {
        generated_tokens: done.generated,
        prompt_tokens: done.prompt_tokens,
        prefill_ms: done.prompt_ms,
        decode_ms: done.decode_ms,
        decode_tokens_per_second: token_rate(done.generated, done.decode_ms),
        finish: finish_name(done.finish),
        reused_tokens: done.reused,
        drafts_accepted: done.drafts_accepted,
        drafts_offered: done.drafts_offered,
        expert_hits: done.expert_hits,
        expert_lookups: done.expert_lookups,
    }
}

impl GenerationMetrics {
    /// Metrics that also list settled generations in a process-wide [`History`].
    pub fn with_history() -> Self {
        Self {
            history: Some(History::leak()),
            ..Self::default()
        }
    }

    fn settle(&mut self, finish: &'static str, done: Option<&Done>) {
        let started = self.started_wall.take();
        let Some(history) = self.history else { return };
        let (now, started) = (SystemTime::now(), started.unwrap_or_else(SystemTime::now));
        history.record(Finished {
            time: unix_seconds(started),
            duration_s: now.duration_since(started).map_or(0.0, |d| d.as_secs_f64()),
            finish,
            prompt_tokens: done.map(|d| d.prompt_tokens),
            reused: done.and_then(|d| d.reused),
            output_tokens: done.map(|d| d.generated),
            prompt_ms: done.map(|d| d.prompt_ms),
            decode_ms: done.map(|d| d.decode_ms),
            expert_hits: done.and_then(|d| d.expert_hits),
            expert_lookups: done.and_then(|d| d.expert_lookups),
            drafts_offered: done.and_then(|d| d.drafts_offered),
            drafts_accepted: done.and_then(|d| d.drafts_accepted),
        });
    }

    pub fn start(&mut self) {
        self.started = self.started.saturating_add(1);
        self.active_since = Some(SystemClock.now());
        self.started_wall = Some(SystemTime::now());
    }

    pub fn fail(&mut self) {
        if self.active_since.take().is_some() {
            self.failed_or_interrupted = self.failed_or_interrupted.saturating_add(1);
            self.settle("error", None);
        }
    }

    pub fn finish(&mut self, done: &Done, disconnected: bool) {
        self.active_since = None;
        self.settle(
            if disconnected {
                "disconnect"
            } else {
                finish_name(done.finish)
            },
            Some(done),
        );
        if disconnected || done.finish == Finish::Cancel {
            self.cancelled = self.cancelled.saturating_add(1);
        } else {
            self.completed = self.completed.saturating_add(1);
        }
        self.done_generated_tokens = self.done_generated_tokens.saturating_add(done.generated);
        self.done_prompt_tokens = self.done_prompt_tokens.saturating_add(done.prompt_tokens);
        // Parser rejects negative/nonfinite individual timings; cap sum overflow.
        self.done_decode_ms = (self.done_decode_ms + done.decode_ms).min(f64::MAX);
        self.done_prefill_ms = (self.done_prefill_ms + done.prompt_ms).min(f64::MAX);
        self.last_done = Some(summary_of(done));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(line: &str) -> Done {
        let crate::wire::Event::Done(done) = crate::wire::parse_line(line).unwrap().unwrap() else {
            panic!()
        };
        done
    }

    #[test]
    fn unavailable_rates_are_null_and_disconnected_done_is_cancelled() {
        assert_eq!(token_rate(10, 0.0), None);
        assert_eq!(token_rate(10, f64::MIN_POSITIVE), None);
        assert_eq!(token_rate(10, 20.0), Some(500.0));
        let done = done("DONE 2 3 1.0 4.0 stop");
        let mut metrics = GenerationMetrics::default();
        metrics.start();
        metrics.finish(&done, true);
        metrics.fail();
        assert_eq!(
            (
                metrics.completed,
                metrics.cancelled,
                metrics.failed_or_interrupted
            ),
            (0, 1, 0)
        );
        assert_eq!(metrics.last_done.unwrap().finish, "stop");
        assert_eq!(
            token_rate(metrics.done_generated_tokens, metrics.done_decode_ms),
            Some(500.0)
        );
    }

    #[test]
    fn settled_generations_are_listed_newest_first_with_totals() {
        let mut metrics = GenerationMetrics::with_history();
        let history = metrics.history.unwrap();
        assert_eq!(history.kept(), 0);
        metrics.start();
        metrics.finish(&done("DONE 20 100 250.0 1000.0 length"), false);
        metrics.start();
        metrics.finish(&done("DONE 4 50 10.0 40.0 stop"), true);
        metrics.start();
        metrics.fail();
        // an attempt that was never started has nothing to settle
        metrics.fail();
        assert_eq!(history.kept(), 3);
        let listed = history.requests(Some(2));
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0]["finish"], "error");
        assert!(listed[0]["prompt_tokens"].is_null() && listed[0]["decode_tok_s"].is_null());
        assert_eq!(listed[1]["finish"], "disconnect");
        assert_oldest_request_figures(history);
        assert_history_totals(history);
    }

    /// The oldest settled request is the length-limited one, and the totals add up all three.
    fn assert_oldest_request_figures(history: &History) {
        let all = history.requests(None);
        assert_eq!(all[2]["finish"], "length");
        assert_eq!(all[2]["prompt_tokens"], 100);
        assert_eq!(all[2]["output_tokens"], 20);
        assert_eq!(all[2]["decode_tok_s"], 20.0);
        assert!(all[2]["hit_rate"].is_null());
    }

    fn assert_history_totals(history: &History) {
        let totals = history.totals();
        assert_eq!(totals["requests"], 3);
        assert_eq!(totals["prompt_tokens"], 150);
        assert_eq!(totals["output_tokens"], 24);
        assert_eq!(totals["decode_ms"], 1040.0);
        assert!(totals["since"].as_f64().unwrap() > 1.0e9);
    }

    #[test]
    fn the_history_is_bounded() {
        let mut metrics = GenerationMetrics::with_history();
        for _ in 0..HISTORY_KEPT + 7 {
            metrics.start();
            metrics.finish(&done("DONE 1 1 1.0 1.0 stop"), false);
        }
        let history = metrics.history.unwrap();
        assert_eq!(history.kept(), HISTORY_KEPT);
        // the totals still count every request
        assert_eq!(history.totals()["requests"], HISTORY_KEPT as u64 + 7);
    }

    #[test]
    fn a_bare_metrics_value_lists_nothing_and_does_not_fail() {
        let mut metrics = GenerationMetrics::default();
        metrics.start();
        metrics.fail();
        assert!(metrics.history.is_none());
        assert_eq!(metrics.failed_or_interrupted, 1);
    }
}
