//! Payload-free engine telemetry, scoped to one control-plane process.
use std::time::Instant;

use serde::Serialize;

use crate::wire::{Done, Finish};

#[derive(Clone, Copy, Default, Serialize)]
pub struct GenerationMetrics {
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

impl GenerationMetrics {
    pub fn start(&mut self) {
        self.started = self.started.saturating_add(1);
        self.active_since = Some(Instant::now());
    }

    pub fn fail(&mut self) {
        if self.active_since.take().is_some() {
            self.failed_or_interrupted = self.failed_or_interrupted.saturating_add(1);
        }
    }

    pub fn finish(&mut self, done: &Done, disconnected: bool) {
        self.active_since = None;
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
        self.last_done = Some(GenerationSummary {
            generated_tokens: done.generated,
            prompt_tokens: done.prompt_tokens,
            prefill_ms: done.prompt_ms,
            decode_ms: done.decode_ms,
            decode_tokens_per_second: token_rate(done.generated, done.decode_ms),
            finish: match done.finish {
                Finish::Stop => "stop",
                Finish::Length => "length",
                Finish::Cancel => "cancel",
            },
            reused_tokens: done.reused,
            drafts_accepted: done.drafts_accepted,
            drafts_offered: done.drafts_offered,
            expert_hits: done.expert_hits,
            expert_lookups: done.expert_lookups,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unavailable_rates_are_null_and_disconnected_done_is_cancelled() {
        assert_eq!(token_rate(10, 0.0), None);
        assert_eq!(token_rate(10, f64::MIN_POSITIVE), None);
        assert_eq!(token_rate(10, 20.0), Some(500.0));
        let crate::wire::Event::Done(done) = crate::wire::parse_line("DONE 2 3 1.0 4.0 stop")
            .unwrap()
            .unwrap()
        else {
            panic!()
        };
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
}
