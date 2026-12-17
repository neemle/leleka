//! The last finished requests, kept in memory for the status page.
//!
//! The same rule as the log line next door: numbers and fixed words. A row is built from the [`Record`](super::Record)
//! of the request that ended and takes none of the fields that name it — no request id, no session tag, no model,
//! no error message — only the counts, the timings, and the two fixed vocabularies as enums.
use std::{
    collections::VecDeque,
    sync::{Mutex, atomic::AtomicU64, atomic::Ordering},
};

use serde::Serialize;

use super::Record;

/// Rows kept. A socket that joins is shown the last of them; this is what the memory costs.
pub const ROWS_KEPT: usize = 120;

/// How a generation ended: the seven words the request log uses, as an enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Stop,
    Length,
    Cancel,
    Disconnect,
    Error,
    Rejected,
    Abandoned,
}

/// Why it ended that way, when the answer is one of ours: the twelve classes of the request log, as an enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorClass {
    None,
    Stall,
    Deadline,
    MemoryPressure,
    EngineRefused,
    EngineLost,
    StreamEnded,
    CancelTimeout,
    BadRequest,
    Overloaded,
    Unavailable,
    Other,
}

/// One finished request, as the page shows it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Row {
    /// Wall-clock milliseconds of the moment it ended.
    pub at_ms: u64,
    pub outcome: Outcome,
    pub error_class: ErrorClass,
    pub prompt_tokens: Option<u64>,
    /// The prompt tokens the prefix cache gave back.
    pub cached_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// The wait for the engine, and the time to the first token, both from admission.
    pub queue_ms: Option<u64>,
    pub ttft_ms: Option<u64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub total_ms: u64,
    /// The engine was lost while this request was in flight.
    pub restart: bool,
}

const OUTCOME_NAMES: [(&str, Outcome); 7] = [
    ("stop", Outcome::Stop),
    ("length", Outcome::Length),
    ("cancel", Outcome::Cancel),
    ("disconnect", Outcome::Disconnect),
    ("error", Outcome::Error),
    ("rejected", Outcome::Rejected),
    ("abandoned", Outcome::Abandoned),
];

const ERROR_NAMES: [(&str, ErrorClass); 12] = [
    ("none", ErrorClass::None),
    ("stall", ErrorClass::Stall),
    ("deadline", ErrorClass::Deadline),
    ("memory_pressure", ErrorClass::MemoryPressure),
    ("engine_refused", ErrorClass::EngineRefused),
    ("engine_lost", ErrorClass::EngineLost),
    ("stream_ended", ErrorClass::StreamEnded),
    ("cancel_timeout", ErrorClass::CancelTimeout),
    ("bad_request", ErrorClass::BadRequest),
    ("overloaded", ErrorClass::Overloaded),
    ("unavailable", ErrorClass::Unavailable),
    ("other", ErrorClass::Other),
];

/// The word of `OUTCOMES` as the enum it names; an unknown word is `error`.
pub fn outcome_of(name: &str) -> Outcome {
    OUTCOME_NAMES.iter().find(|(word, _)| *word == name).map_or(Outcome::Error, |(_, value)| *value)
}

/// The word of `ERROR_CLASSES` as the enum it names; an unknown word is `other`.
pub fn error_class_of(name: &str) -> ErrorClass {
    ERROR_NAMES.iter().find(|(word, _)| *word == name).map_or(ErrorClass::Other, |(_, value)| *value)
}

/// The row the status page shows for one finished request: the numbers of the log line and its two fixed
/// words, and none of the fields that name the request.
pub fn row_of(record: &Record) -> Row {
    Row {
        at_ms: leleka_obs::now_ms(),
        outcome: outcome_of(record.outcome),
        error_class: error_class_of(record.error_class),
        prompt_tokens: record.prompt_tokens,
        cached_tokens: record.cached_tokens,
        output_tokens: record.output_tokens,
        queue_ms: record.queue_ms,
        ttft_ms: record.ttft_ms,
        prefill_tps: record.prefill_tps,
        decode_tps: record.decode_tps,
        total_ms: record.total_ms,
        restart: record.restart,
    }
}

/// The rows, oldest first, each with the sequence number it was given. A pusher asks for "everything after
/// `n`" and so sees each row exactly once without keeping a copy of its own.
#[derive(Default)]
pub struct Rows {
    kept: Mutex<VecDeque<(u64, Row)>>,
    published: AtomicU64,
}

impl Rows {
    /// Add the row that just ended.
    pub fn push(&self, row: Row) {
        let seq = self.published.fetch_add(1, Ordering::Relaxed) + 1;
        let Ok(mut kept) = self.kept.lock() else {
            return;
        };
        if kept.len() == ROWS_KEPT {
            kept.pop_front();
        }
        kept.push_back((seq, row));
    }

    /// The sequence number of the newest row (0: none has been published yet).
    pub fn newest(&self) -> u64 {
        self.published.load(Ordering::Relaxed)
    }

    /// The rows published after sequence `after`, oldest first.
    pub fn since(&self, after: u64) -> Vec<Row> {
        let Ok(kept) = self.kept.lock() else {
            return Vec::new();
        };
        kept.iter().filter(|(seq, _)| *seq > after).map(|(_, row)| *row).collect()
    }

    /// The last `limit` rows, oldest first.
    pub fn last(&self, limit: usize) -> Vec<Row> {
        let Ok(kept) = self.kept.lock() else {
            return Vec::new();
        };
        kept.iter().rev().take(limit).map(|(_, row)| *row).rev().collect()
    }
}
