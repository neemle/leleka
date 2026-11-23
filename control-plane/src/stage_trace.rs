//! Env-gated per-stage timing of the host side of a request (`STRATA_STAGE_TRACE=1`).
//!
//! The control plane's cost outside the engine is a sum of small stages (body read and JSON parse, validation, chat
//! template, tokenization, prompt text for the engine, event pump, response assembly). With the variable unset a span
//! is one relaxed atomic load and no clock read; with `STRATA_STAGE_TRACE=1` every span adds its monotonic duration to
//! a per-stage accumulator that [`drain`] hands out (the replay harness `examples/cp_replay.rs` reads it after each
//! request), and with `STRATA_STAGE_TRACE=log` each span also writes one `stage <name> <ms> t_unix_ms=<end>` line to
//! stderr. Spans never carry request content, only names and durations.
use crate::env_settings::StageTrace;
use leleka_obs::time::{Clock, SystemClock};
use std::{
    collections::BTreeMap,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};

const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;
const LOG: u8 = 3;

static MODE: AtomicU8 = AtomicU8::new(UNSET);

fn mode() -> u8 {
    match MODE.load(Ordering::Relaxed) {
        UNSET => {
            let value = match crate::env_settings::stage_trace() {
                StageTrace::Spans => ON,
                StageTrace::SpansAndLog => LOG,
                StageTrace::Off => OFF,
            };
            MODE.store(value, Ordering::Relaxed);
            value
        }
        other => other,
    }
}

/// Switch tracing on from code (the replay harness); the environment variable does the same for a server.
pub fn enable() {
    MODE.store(ON, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    mode() >= ON
}

fn table() -> &'static Mutex<BTreeMap<&'static str, (f64, u32)>> {
    static TABLE: OnceLock<Mutex<BTreeMap<&'static str, (f64, u32)>>> = OnceLock::new();
    TABLE.get_or_init(Default::default)
}

/// Add `elapsed` to the stage `name`.
pub fn record(name: &'static str, elapsed: Duration) {
    let current = mode();
    if current < ON {
        return;
    }
    if let Ok(mut table) = table().lock() {
        let entry = table.entry(name).or_insert((0.0, 0));
        entry.0 += elapsed.as_secs_f64() * 1000.0;
        entry.1 += 1;
    }
    if current == LOG {
        let unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        leleka_obs::trace_msg(
            "api",
            &format!(
                "stage {name} {:.3} t_unix_ms={unix_ms}",
                elapsed.as_secs_f64() * 1000.0
            ),
        );
    }
}

/// Everything recorded since the last call: stage -> (total ms, spans).
pub fn drain() -> BTreeMap<&'static str, (f64, u32)> {
    table()
        .lock()
        .map(|mut table| std::mem::take(&mut *table))
        .unwrap_or_default()
}

/// A running span; it records on drop.
pub struct Span {
    started: Option<(&'static str, Instant)>,
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((name, started)) = self.started.take() {
            record(name, started.elapsed());
        }
    }
}

pub fn span(name: &'static str) -> Span {
    Span {
        started: (mode() >= ON).then(|| (name, SystemClock.now())),
    }
}

/// Run `work` inside the span `name`.
pub fn time<T>(name: &'static str, work: impl FnOnce() -> T) -> T {
    let _span = span(name);
    work()
}
