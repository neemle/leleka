//! Log output: writes lines to stderr or the request log file, with the rate-limited emit family (emit, emit_always,
//! record for per-request lines, level shortcuts) and request id generation.

use std::io::Write as _;
use super::{
    EventHead, Field, FileSink, Format, LIMITER, Level, Mutex, OnceLock, Settings, V, format_line, now_ms, rate,
    redact, settings,
};

pub(super) fn write_stderr(line: &str) {
    let mut stderr = std::io::stderr().lock();
    let mut buffer = String::with_capacity(line.len() + 1);
    buffer.push_str(line);
    buffer.push('\n');
    let _ = stderr.write_all(buffer.as_bytes());
}

impl FileSink {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into(), file: Mutex::new(None) }
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Append `line` and a newline in one write (an `O_APPEND` write of this size is not interleaved with other
    /// writers). Returns the bytes written, 0 on failure.
    pub fn write_line(&self, line: &str) -> usize {
        let Ok(mut slot) = self.file.lock() else { return 0 };
        if slot.is_none() {
            if let Some(parent) = self.path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            *slot = std::fs::OpenOptions::new().create(true).append(true).open(&self.path).ok();
        }
        let Some(file) = slot.as_mut() else { return 0 };
        let mut buffer = String::with_capacity(line.len() + 1);
        buffer.push_str(line);
        buffer.push('\n');
        if file.write_all(buffer.as_bytes()).is_ok() {
            buffer.len()
        } else {
            // the file was rotated away or the disk is full: reopen next time
            *slot = None;
            0
        }
    }
}

pub(super) fn request_sink() -> Option<&'static FileSink> {
    static SINK: OnceLock<Option<FileSink>> = OnceLock::new();
    SINK.get_or_init(|| crate::level::request_log_path().map(FileSink::new)).as_ref()
}

/// Log an event, rate limited per `comp:ev`. Below the configured level nothing happens.
pub fn emit(level: Level, comp: &str, ev: &str, fields: &[Field<'_>]) {
    emit_keyed(level, comp, ev, &format!("{comp}:{ev}"), fields);
}

/// Like [`emit`] with an explicit limiter key (a call site).
pub fn emit_keyed(level: Level, comp: &str, ev: &str, key: &str, fields: &[Field<'_>]) {
    let settings = settings();
    if level < settings.min_level {
        return;
    }
    if settings.legacy {
        if let [("msg", V::Str(msg))] = fields {
            write_stderr(&redact::scrub(msg));
            return;
        }
        let text = Settings { format: Format::Text, ..*settings };
        write_stderr(&format_line(&text, EventHead { ts_ms: now_ms(), level, comp, ev }, fields, 0));
        return;
    }
    let now = now_ms();
    let suppressed = match LIMITER.check(key, rate::Policy::DEFAULT, now) {
        rate::Verdict::Allow { suppressed } => suppressed,
        rate::Verdict::Drop => return,
    };
    write_stderr(&format_line(settings, EventHead { ts_ms: now, level, comp, ev }, fields, suppressed));
}

/// Log an event that is never sampled: lifecycle transitions, which are rare by nature.
pub fn emit_always(level: Level, comp: &str, ev: &str, fields: &[Field<'_>]) {
    let settings = settings();
    if level >= settings.min_level {
        write_stderr(&format_line(settings, EventHead { ts_ms: now_ms(), level, comp, ev }, fields, 0));
    }
}

/// A free-text legacy line (`ev` = `msg`), rate limited per call site.
pub fn emit_msg(level: Level, comp: &str, site: &str, msg: &str) {
    emit_keyed(level, comp, "msg", site, &[("msg", V::Str(msg))]);
}

/// A line the operator switched on explicitly (a trace switch): written as free text, never sampled.
pub fn trace_msg(comp: &str, msg: &str) {
    let settings = settings();
    if settings.legacy {
        write_stderr(&redact::scrub(msg));
    } else {
        write_stderr(&format_line(
            settings,
            EventHead { ts_ms: now_ms(), level: Level::Info, comp, ev: "trace" },
            &[("msg", V::Str(msg))],
            0,
        ));
    }
}

/// A line whose exact text the lab scripts parse (`generation start: ...`): written only under `LELEKA_LOG_LEGACY=1`,
/// because the structured per-request record carries the same figures.
pub fn legacy_line(msg: &str) {
    if settings().legacy {
        write_stderr(&redact::scrub(msg));
    }
}

/// A per-request record: never sampled (one per request is the product), written to `LELEKA_REQUEST_LOG` when set
/// (so it is rotated with the other logs and outlives the noisy ones), else to stderr. Returns the line length.
pub fn record(comp: &str, ev: &str, fields: &[Field<'_>]) -> usize {
    let settings = settings();
    let line = format_line(settings, EventHead { ts_ms: now_ms(), level: Level::Info, comp, ev }, fields, 0);
    match request_sink() {
        Some(sink) => {
            sink.write_line(&line);
        }
        None => write_stderr(&line),
    }
    line.len()
}

pub fn debug(comp: &str, ev: &str, fields: &[Field<'_>]) {
    emit(Level::Debug, comp, ev, fields);
}
pub fn info(comp: &str, ev: &str, fields: &[Field<'_>]) {
    emit(Level::Info, comp, ev, fields);
}
pub fn warn(comp: &str, ev: &str, fields: &[Field<'_>]) {
    emit(Level::Warn, comp, ev, fields);
}
pub fn error(comp: &str, ev: &str, fields: &[Field<'_>]) {
    emit(Level::Error, comp, ev, fields);
}

/// A request id: `req-` + milliseconds since the epoch in hex + a per-process counter. Sorts by time, never repeats in
/// a process, and does not repeat across restarts (the clock moved on).
pub fn new_request_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    format!("req-{:x}-{:03x}", now_ms(), COUNTER.fetch_add(1, Ordering::Relaxed) & 0xfff)
}
