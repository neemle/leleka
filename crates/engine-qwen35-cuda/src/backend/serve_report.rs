//! What one Generate reports: the weight-cache counters, the terminal verdict and the measurement.
use super::{
    CacheCounts, Conversations, Exchange, FinishReason, GenerationFailure, GenerationTerminal, Outcome, Serving,
    Weights, measurement,
};
use crate::qwen_forward::dense_weight_cache::DenseCacheCounters;
use crate::qwen_forward::moe_weight_cache::WeightCacheCounters;

/// The weight-cache counters at one moment.
#[derive(Clone, Copy)]
pub(super) struct Counters {
    pub(super) moe: WeightCacheCounters,
    pub(super) dense: DenseCacheCounters,
}
impl Counters {
    pub(super) fn of(weights: &Weights<'_, '_>) -> Self {
        Self { moe: weights.moe_cache.counters(), dense: weights.dense_cache.counters() }
    }
    pub(super) fn counts(self) -> CacheCounts {
        let (m, d) = (self.moe, self.dense);
        CacheCounts {
            expert_hits: m.hits,
            expert_misses: m.misses,
            expert_source_bytes: m.read_bytes,
            expert_upload_bytes: m.upload_bytes,
            expert_eviction_bytes: m.eviction_bytes,
            dense_hits: d.hits,
            dense_source_bytes: d.read_bytes,
            dense_upload_bytes: d.upload_bytes,
        }
    }
}

/// The weight-cache counters this generation moved, as one stderr line.
pub(super) fn log_generation_cache(sv: &Serving<'_, '_, '_>, before: Counters, outcome: &Outcome) {
    use std::io::Write;
    let after = Counters::of(sv.weights);
    let label = match outcome {
        Ok(_) => "completed",
        Err(GenerationFailure::Cancelled) => "cancelled",
        Err(GenerationFailure::Backend(_)) => "failed",
    };
    let allocated = sv.context.allocated_bytes();
    let line = generation_cache_line(before, after, (sv.weights.mtp_resident_bytes, allocated), label);
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

pub(super) fn generation_cache_line(
    before: Counters,
    after: Counters,
    (mtp_resident_bytes, allocated): (u64, usize),
    outcome: &str,
) -> String {
    let [hits, misses, source, upload, eviction] = moe_deltas(before.moe, after.moe);
    let [dense_hits, dense_source, dense_upload] = dense_deltas(before.dense, after.dense);
    // Resident main bytes are successful uploads less successful
    // LRU frees; eager MTP/dense weights are never eviction victims.
    let main_resident =
        after.moe.upload_bytes.saturating_sub(mtp_resident_bytes).saturating_sub(after.moe.eviction_bytes);
    let resident_dense = after.dense.upload_bytes;
    format!(
        "leleka-weight-cache phase=generation outcome={outcome} hits={hits} misses={misses} \
         source_bytes={source} upload_bytes={upload} eviction_bytes={eviction} dense_hits={dense_hits} \
         dense_source_bytes={dense_source} dense_upload_bytes={dense_upload} \
         resident_main_bytes={main_resident} resident_dense_bytes={resident_dense} \
         resident_mtp_bytes={mtp_resident_bytes} context_allocated_bytes={allocated}"
    )
}

/// Hits, misses, source, upload and eviction bytes the MoE cache moved between two snapshots.
pub(super) fn moe_deltas(before: WeightCacheCounters, after: WeightCacheCounters) -> [u64; 5] {
    [
        after.hits.saturating_sub(before.hits),
        after.misses.saturating_sub(before.misses),
        after.read_bytes.saturating_sub(before.read_bytes),
        after.upload_bytes.saturating_sub(before.upload_bytes),
        after.eviction_bytes.saturating_sub(before.eviction_bytes),
    ]
}

/// Hits, source and upload bytes the dense cache moved between two snapshots.
pub(super) fn dense_deltas(before: DenseCacheCounters, after: DenseCacheCounters) -> [u64; 3] {
    [
        after.hits.saturating_sub(before.hits),
        after.read_bytes.saturating_sub(before.read_bytes),
        after.upload_bytes.saturating_sub(before.upload_bytes),
    ]
}

/// What the finished generation says about itself, taken before the result is consumed.
pub(super) struct Verdict {
    pub(super) ok: bool,
    pub(super) stopped: bool,
    pub(super) usage: Option<(u64, u64, u64)>,
}

pub(super) fn verdict(outcome: &Outcome) -> Verdict {
    Verdict {
        ok: outcome.is_ok(),
        // Length truncation is not admitted as a reusable public result.
        stopped: matches!(outcome, Ok((FinishReason::Stop, _))),
        usage: match outcome {
            Ok((_, usage)) => Some((usage.input_tokens, usage.output_tokens, usage.reused_input_tokens)),
            Err(_) => None,
        },
    }
}

pub(super) fn terminal_of(outcome: Outcome) -> GenerationTerminal {
    match outcome {
        Ok((reason, usage)) => GenerationTerminal::Completed { reason, usage },
        Err(GenerationFailure::Cancelled) => GenerationTerminal::Cancelled,
        Err(GenerationFailure::Backend(error)) => {
            GenerationTerminal::Failed { code: error.code, message: error.message, retryable: false }
        }
    }
}

pub(super) fn deliver_measurement(sv: &Serving<'_, '_, '_>, x: &mut Exchange<'_>, verdict: &Verdict, published: bool) {
    let (Some(observer), Some(measured)) = (sv.env.observer, x.measured.take()) else {
        return;
    };
    let after = Counters::of(sv.weights).counts();
    let caches = measurement::CacheSpan { before: x.before.counts(), after };
    let ending = measurement::RequestEnding {
        is_completed: verdict.ok,
        is_stopped: verdict.stopped,
        is_terminal_published: published,
    };
    let record = measured.into_inner().finish(caches, ending, verdict.usage);
    if !measurement::notify(observer, record) {
        use std::io::Write;
        // Fixed delivery status only; no request, IDs, paths or data.
        let _ = writeln!(std::io::stderr().lock(), "leleka-evaluation observation-delivery=failed");
    }
}

pub(super) fn log_conversation_events(conversations: &mut Conversations<'_>) {
    use std::io::Write;
    for event in conversations.take_events() {
        let _ = writeln!(std::io::stderr().lock(), "leleka-{event}");
    }
}
