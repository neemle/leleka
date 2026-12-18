//! The busy periods of the engine over the window the charts show.
//!
//! A burst of short requests a minute apart is what the owner actually watches, and on a 30-minute chart of
//! one-second samples it is invisible: each request is one point wide. The periods here are the answer - one
//! bar per run of overlapping requests, from the first start to the last end - and the share of each minute
//! the engine was busy is computed from them, so quiet and busy are comparable at a glance.
use std::collections::VecDeque;

use super::{rates::Span, ring::WINDOW_SECS};
use crate::request_log::Row;

/// Periods kept. A period is a fixed struct, so this bounds the memory the strip costs.
const MAX_SPANS: usize = 512;
/// The minute the busy percentage is measured over.
const MINUTE_MS: u64 = 60_000;
/// Finished requests kept for the per-minute figures. Three numbers each, so this bounds what they cost.
const MAX_FINISHED: usize = 512;

#[derive(Default)]
pub struct Activity {
    spans: VecDeque<Span>,
    /// The requests that finished, oldest first: the moment it ended, its prompt tokens, and the tokens the
    /// prefix cache gave back. Three numbers each, so the per-minute figures have a bound.
    finished: VecDeque<(u64, u64, u64)>,
}

impl Activity {
    /// A generation started. A start inside a period that is already open joins that period.
    pub fn started(&mut self, at_ms: u64) {
        match self.spans.back_mut() {
            Some(open) if open.end_ms.is_none() => open.requests += 1,
            _ => self.spans.push_back(Span {
                start_ms: at_ms,
                end_ms: None,
                requests: 1,
                prompt_tokens: None,
                cached_tokens: None,
                output_tokens: None,
            }),
        }
        if self.spans.len() > MAX_SPANS {
            self.spans.pop_front();
        }
    }

    /// The engine has no generation running: the open period ends here.
    pub fn ended(&mut self, at_ms: u64) {
        if let Some(open) = self.spans.back_mut() {
            open.end_ms = Some(at_ms.max(open.start_ms));
        }
    }

    /// A finished request: its numbers join the period it ran in. A request that ended without the engine ever
    /// reporting it as running still occupied the engine, so it gets a period of its own length.
    pub fn note_request(&mut self, row: &Row) {
        let end = row.at_ms;
        let start = end.saturating_sub(row.total_ms);
        self.finished.push_back((end, row.prompt_tokens.unwrap_or(0), row.cached_tokens.unwrap_or(0)));
        if self.finished.len() > MAX_FINISHED {
            self.finished.pop_front();
        }
        let open = self.spans.back_mut().filter(|span| span.end_ms.is_none());
        let Some(span) = open else {
            self.spans.push_back(Span {
                start_ms: start,
                end_ms: Some(end),
                requests: 1,
                prompt_tokens: row.prompt_tokens,
                cached_tokens: row.cached_tokens,
                output_tokens: row.output_tokens,
            });
            return;
        };
        span.prompt_tokens = Some(span.prompt_tokens.unwrap_or(0).saturating_add(row.prompt_tokens.unwrap_or(0)));
        span.cached_tokens = Some(span.cached_tokens.unwrap_or(0).saturating_add(row.cached_tokens.unwrap_or(0)));
        span.output_tokens = Some(span.output_tokens.unwrap_or(0).saturating_add(row.output_tokens.unwrap_or(0)));
    }

    /// The periods inside the window, oldest first, with the open one drawn as running.
    pub fn spans(&self, now_ms: u64) -> Vec<Span> {
        let cut = now_ms.saturating_sub(WINDOW_SECS * 1_000);
        self.spans.iter().filter(|span| span.end_ms.unwrap_or(now_ms) >= cut).copied().collect()
    }

    /// The percent of the last minute that was inside a period. `None` when nothing has been observed at all,
    /// which the page draws as a gap; a minute the engine spent idle is zero, on purpose.
    pub fn busy_percent(&self, now_ms: u64) -> Option<f64> {
        if self.spans.is_empty() {
            return None;
        }
        let (from, to) = (now_ms.saturating_sub(MINUTE_MS), now_ms);
        let busy: u64 = self.spans.iter().map(|span| overlap(span, from, to)).sum();
        Some((busy.min(to - from) as f64 / (to - from) as f64 * 1_000.0).round() / 10.0)
    }

    /// The share of the prompt tokens of the requests that finished in the last minute that the prefix cache
    /// served, in percent. `None` when none finished in it, which the page draws as a gap rather than as a zero:
    /// an empty minute says nothing about reuse.
    pub fn reuse_percent(&self, now_ms: u64) -> Option<f64> {
        let from = now_ms.saturating_sub(MINUTE_MS);
        let (mut prompt, mut reused) = (0u64, 0u64);
        for (_, tokens, cached) in self.finished.iter().filter(|(at, ..)| *at >= from) {
            prompt = prompt.saturating_add(*tokens);
            reused = reused.saturating_add(*cached);
        }
        (prompt > 0).then(|| (reused.min(prompt) as f64 / prompt as f64 * 1_000.0).round() / 10.0)
    }

    /// How many requests finished in the last minute. Zero is a measurement here: a quiet minute is quiet.
    pub fn requests_in_minute(&self, now_ms: u64) -> u64 {
        let from = now_ms.saturating_sub(MINUTE_MS);
        self.finished.iter().filter(|(at, ..)| *at >= from).count() as u64
    }

    /// The period that changed last, so the page can be told about one bar instead of the whole strip.
    pub fn newest(&self) -> Option<Span> {
        self.spans.back().copied()
    }

    /// Forget what has left the window.
    pub fn prune(&mut self, now_ms: u64) {
        let cut = now_ms.saturating_sub(WINDOW_SECS * 1_000);
        while self.spans.front().is_some_and(|span| span.end_ms.is_some_and(|end| end < cut)) {
            self.spans.pop_front();
        }
        let out_of_the_minute = now_ms.saturating_sub(MINUTE_MS);
        while self.finished.front().is_some_and(|(at, ..)| *at < out_of_the_minute) {
            self.finished.pop_front();
        }
    }
}

/// The milliseconds of a period that fall inside a window.
fn overlap(span: &Span, from: u64, to: u64) -> u64 {
    let start = span.start_ms.max(from);
    let end = span.end_ms.unwrap_or(to).min(to);
    end.saturating_sub(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_log::{ErrorClass, Outcome, Row};

    fn row(at_ms: u64, total_ms: u64, prompt: u64, cached: u64, output: u64) -> Row {
        Row {
            at_ms,
            outcome: Outcome::Stop,
            error_class: ErrorClass::None,
            prompt_tokens: Some(prompt),
            cached_tokens: Some(cached),
            output_tokens: Some(output),
            queue_ms: None,
            ttft_ms: None,
            prefill_tps: None,
            decode_tps: None,
            total_ms,
            restart: false,
        }
    }

    /// A run of overlapping requests is one period, and the numbers of every request in it add up.
    #[test]
    fn overlapping_requests_are_one_period() {
        let mut activity = Activity::default();
        activity.started(1_000);
        activity.started(2_000);
        activity.note_request(&row(3_000, 1_000, 100, 40, 5));
        activity.note_request(&row(4_000, 2_000, 200, 60, 9));
        activity.ended(4_000);
        let spans = activity.spans(5_000);
        assert_eq!(spans.len(), 1, "two overlapping requests are one bar");
        assert_eq!((spans[0].start_ms, spans[0].end_ms, spans[0].requests), (1_000, Some(4_000), 2));
        assert_eq!(
            (spans[0].prompt_tokens, spans[0].cached_tokens, spans[0].output_tokens),
            (Some(300), Some(100), Some(14))
        );
    }

    /// The minute is measured as the part of it the engine was inside a period.
    #[test]
    fn the_busy_percent_is_the_share_of_the_minute() {
        let mut activity = Activity::default();
        assert_eq!(activity.busy_percent(100_000), None, "nothing observed is a gap, not zero");
        activity.started(90_000);
        activity.ended(120_000);
        assert_eq!(activity.busy_percent(150_000), Some(50.0), "30 s of the last 60 s");
        activity.started(140_000);
        assert_eq!(activity.busy_percent(150_000), Some(66.7), "the open period counts from the moment it opened");
    }

    /// A period that has left the window is forgotten, and one that is still open is not.
    #[test]
    fn the_strip_forgets_what_left_the_window() {
        let mut activity = Activity::default();
        activity.started(0);
        activity.ended(1_000);
        activity.prune((WINDOW_SECS + 5) * 1_000);
        assert!(activity.spans((WINDOW_SECS + 5) * 1_000).is_empty());
        activity.started((WINDOW_SECS + 5) * 1_000);
        activity.prune((WINDOW_SECS + 10) * 1_000);
        assert_eq!(activity.spans.len(), 1, "an open period is kept");
    }

    /// The reuse of the last minute is the cached share of the prompt tokens of the requests that finished in
    /// it, and a minute with no finished request is a gap rather than a zero.
    #[test]
    fn the_reuse_and_the_count_of_the_minute_come_from_the_rows_of_that_minute() {
        let mut activity = Activity::default();
        assert_eq!(activity.reuse_percent(100_000), None, "no request finished: no reuse figure");
        assert_eq!(activity.requests_in_minute(100_000), 0);
        activity.note_request(&row(90_000, 1_000, 1_000, 250, 5));
        activity.note_request(&row(95_000, 1_000, 3_000, 1_500, 9));
        assert_eq!(activity.reuse_percent(120_000), Some(43.8), "1750 of 4000 prompt tokens");
        assert_eq!(activity.requests_in_minute(120_000), 2);
        assert_eq!(activity.reuse_percent(156_000), None, "both requests have left the minute");
        assert_eq!(activity.requests_in_minute(156_000), 0);
    }
}
