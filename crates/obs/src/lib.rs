//! Structured events for every Leleka process: one line per event, UTC millisecond timestamp, level, component, event
//! name and flat key/value fields; JSON lines when the output is a file (what the supervisor hands the children),
//! `key=value` text on a terminal. std only.
//!
//! Rules this crate enforces for every line, whoever wrote the call:
//! * text a user wrote (prompts, completions, tool arguments) and credentials never appear, see [`redact`];
//! * the volume is bounded: each event key has a token bucket ([`rate`]), values and lines are capped;
//! * a failure to write is ignored (a log consumer that went away must not take a request down).
//!
//! Environment: `LELEKA_LOG_LEVEL=debug|info|warn|error` (default info), `LELEKA_LOG_FORMAT=json|text|auto`
//! (auto: JSON unless stderr is a terminal), `LELEKA_LOG_DEBUG=1` (debug level, and the length of redacted text values
//! is logged next to the redaction marker; the text itself never is), `LELEKA_REQUEST_LOG=PATH` (the per-request
//! records go to this file instead of stderr), `LELEKA_LOG_LEGACY=1` (the lab scripts' plain lines, unsampled).
pub mod hist;
pub mod rate;
pub mod redact;
pub mod time;

pub use redact::{KeyClass, classify_key, register_secret};
pub use time::{format_utc_ms, now_ms, parse_duration_ms, parse_utc_ms};

use std::fmt::Write as _;
use std::io::{IsTerminal, Write as _};
use std::sync::{Mutex, OnceLock};

/// Longest string value in a line; longer ones are cut and end in `~`.
pub const MAX_VALUE: usize = 240;
/// Longest `msg` value (free text from a legacy call site).
pub const MAX_MSG: usize = 480;
/// Hard bound of a whole line, newline excluded.
pub const MAX_LINE: usize = 1536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        }
    }

    pub fn parse(text: &str) -> Option<Level> {
        match text.trim().to_ascii_lowercase().as_str() {
            "debug" | "trace" => Some(Level::Debug),
            "info" => Some(Level::Info),
            "warn" | "warning" => Some(Level::Warn),
            "error" | "err" => Some(Level::Error),
            _ => None,
        }
    }
}

/// A field value.
#[derive(Clone, Copy, Debug)]
pub enum V<'a> {
    Str(&'a str),
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Null,
}

impl<'a> From<&'a str> for V<'a> {
    fn from(v: &'a str) -> Self {
        V::Str(v)
    }
}
impl<'a> From<&'a String> for V<'a> {
    fn from(v: &'a String) -> Self {
        V::Str(v)
    }
}
impl From<u64> for V<'_> {
    fn from(v: u64) -> Self {
        V::UInt(v)
    }
}
impl From<u32> for V<'_> {
    fn from(v: u32) -> Self {
        V::UInt(u64::from(v))
    }
}
impl From<usize> for V<'_> {
    fn from(v: usize) -> Self {
        V::UInt(v as u64)
    }
}
impl From<i64> for V<'_> {
    fn from(v: i64) -> Self {
        V::Int(v)
    }
}
impl From<i32> for V<'_> {
    fn from(v: i32) -> Self {
        V::Int(i64::from(v))
    }
}
impl From<f64> for V<'_> {
    fn from(v: f64) -> Self {
        V::Float(v)
    }
}
impl From<bool> for V<'_> {
    fn from(v: bool) -> Self {
        V::Bool(v)
    }
}
impl<'a, T: Into<V<'a>>> From<Option<T>> for V<'a> {
    fn from(v: Option<T>) -> Self {
        v.map_or(V::Null, Into::into)
    }
}

pub type Field<'a> = (&'a str, V<'a>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Json,
    Text,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub min_level: Level,
    pub format: Format,
    /// `LELEKA_LOG_DEBUG`: debug level on, and the *length* of redacted text values is logged.
    pub debug: bool,
    /// `LELEKA_LOG_LEGACY=1`: the lab's unstructured lines exactly as before (no JSON, no sampling) for the scripts that
    /// parse them; the secret scrub still applies.
    pub legacy: bool,
}

impl Settings {
    pub fn from_env(get: impl Fn(&str) -> Option<String>, stderr_is_terminal: bool) -> Settings {
        let debug = get("LELEKA_LOG_DEBUG").is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
        let min_level = if debug { Level::Debug } else { get("LELEKA_LOG_LEVEL").and_then(|v| Level::parse(&v)).unwrap_or(Level::Info) };
        // `leleka run` sets LELEKA_LOG_FORMAT=json for its children. A process started by hand keeps the plain lines the lab
        // scripts parse (legacy) when its standard error is a file, and writes key=value text on a terminal.
        let (format, legacy) = match get("LELEKA_LOG_FORMAT").as_deref().map(str::trim) {
            Some("json") => (Format::Json, false),
            Some("text") => (Format::Text, false),
            Some("legacy") => (Format::Text, true),
            _ => (Format::Text, !stderr_is_terminal),
        };
        let legacy = legacy || get("LELEKA_LOG_LEGACY").is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
        Settings { min_level, format, debug, legacy }
    }
}

static SETTINGS: OnceLock<Settings> = OnceLock::new();

pub fn settings() -> &'static Settings {
    SETTINGS.get_or_init(|| Settings::from_env(|name| std::env::var(name).ok(), std::io::stderr().is_terminal()))
}

fn json_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn clean_key(key: &str) -> String {
    key.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c.to_ascii_lowercase() } else { '_' }).collect()
}

enum Rendered {
    Str(String),
    Raw(String),
}

/// One field after redaction and capping. A text-class string becomes `[redacted]`, and with the debug opt-in an extra
/// `<key>_len` number; a credential becomes `[redacted]`.
fn render_fields(settings: &Settings, fields: &[Field<'_>]) -> Vec<(String, Rendered)> {
    let mut out = Vec::with_capacity(fields.len() + 1);
    for (key, value) in fields {
        let key = clean_key(key);
        match *value {
            V::Str(text) => {
                let limit = if key == "msg" { MAX_MSG } else { MAX_VALUE };
                match classify_key(&key) {
                    KeyClass::Secret => out.push((key, Rendered::Str(redact::MARK.to_owned()))),
                    KeyClass::Text => {
                        if settings.debug {
                            out.push((format!("{key}_len"), Rendered::Raw(text.len().to_string())));
                        }
                        out.push((key, Rendered::Str(redact::MARK.to_owned())));
                    }
                    KeyClass::Plain => {
                        let scrubbed = redact::scrub(text);
                        let clipped = redact::clip(&scrubbed, limit);
                        let mut shown = clipped.to_owned();
                        if clipped.len() < scrubbed.len() {
                            shown.push('~');
                        }
                        out.push((key, Rendered::Str(shown)));
                    }
                }
            }
            V::Int(n) => out.push((key, Rendered::Raw(n.to_string()))),
            V::UInt(n) => out.push((key, Rendered::Raw(n.to_string()))),
            V::Float(f) if f.is_finite() => out.push((key, Rendered::Raw(format!("{f}")))),
            V::Float(_) | V::Null => out.push((key, Rendered::Raw("null".to_owned()))),
            V::Bool(b) => out.push((key, Rendered::Raw(b.to_string()))),
        }
    }
    out
}

/// The line for one event (no trailing newline). Pure: the clock and the settings are arguments.
pub fn format_line(settings: &Settings, ts_ms: u64, level: Level, comp: &str, ev: &str, fields: &[Field<'_>], suppressed: u64) -> String {
    let mut rendered = render_fields(settings, fields);
    if suppressed > 0 {
        rendered.push(("suppressed".to_owned(), Rendered::Raw(suppressed.to_string())));
    }
    let comp = clean_key_dash(comp);
    let ev = clean_key_dash(ev);
    let mut truncated = false;
    loop {
        let line = match settings.format {
            Format::Json => json_line(ts_ms, level, &comp, &ev, &rendered),
            Format::Text => text_line(ts_ms, level, &comp, &ev, &rendered),
        };
        if line.len() <= MAX_LINE || rendered.is_empty() {
            return line;
        }
        // Too long: drop fields from the end, behind a `trunc` marker that stays last.
        if truncated {
            if rendered.len() < 2 {
                return line;
            }
            let index = rendered.len() - 2;
            rendered.remove(index);
        } else {
            truncated = true;
            rendered.pop();
            rendered.push(("trunc".to_owned(), Rendered::Raw("true".to_owned())));
        }
    }
}

fn clean_key_dash(text: &str) -> String {
    text.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' { c } else { '_' }).collect()
}

fn json_line(ts_ms: u64, level: Level, comp: &str, ev: &str, fields: &[(String, Rendered)]) -> String {
    let mut line = String::with_capacity(256);
    let _ = write!(line, "{{\"ts\":\"{}\",\"lvl\":\"{}\",\"comp\":", format_utc_ms(ts_ms), level.as_str());
    json_string(comp, &mut line);
    line.push_str(",\"ev\":");
    json_string(ev, &mut line);
    for (key, value) in fields {
        line.push(',');
        json_string(key, &mut line);
        line.push(':');
        match value {
            Rendered::Str(text) => json_string(text, &mut line),
            Rendered::Raw(raw) => line.push_str(raw),
        }
    }
    line.push('}');
    line
}

fn text_line(ts_ms: u64, level: Level, comp: &str, ev: &str, fields: &[(String, Rendered)]) -> String {
    let mut line = format!("{} {:<5} {comp} {ev}", format_utc_ms(ts_ms), level.as_str().to_ascii_uppercase());
    for (key, value) in fields {
        line.push(' ');
        line.push_str(key);
        line.push('=');
        match value {
            Rendered::Str(text) if text.is_empty() || text.contains([' ', '"', '=']) => json_string(text, &mut line),
            Rendered::Str(text) | Rendered::Raw(text) => line.push_str(text),
        }
    }
    line
}

static LIMITER: std::sync::LazyLock<rate::Limiter> = std::sync::LazyLock::new(rate::Limiter::new);

fn write_stderr(line: &str) {
    let mut stderr = std::io::stderr().lock();
    let mut buffer = String::with_capacity(line.len() + 1);
    buffer.push_str(line);
    buffer.push('\n');
    let _ = stderr.write_all(buffer.as_bytes());
}

/// An append-only file that takes whole lines. Opened on first use; every failure is swallowed.
pub struct FileSink {
    path: std::path::PathBuf,
    file: Mutex<Option<std::fs::File>>,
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

fn request_sink() -> Option<&'static FileSink> {
    static SINK: OnceLock<Option<FileSink>> = OnceLock::new();
    SINK.get_or_init(|| std::env::var_os("LELEKA_REQUEST_LOG").filter(|p| !p.is_empty()).map(FileSink::new)).as_ref()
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
        write_stderr(&format_line(&text, now_ms(), level, comp, ev, fields, 0));
        return;
    }
    let now = now_ms();
    let suppressed = match LIMITER.check(key, rate::Policy::DEFAULT, now) {
        rate::Verdict::Allow { suppressed } => suppressed,
        rate::Verdict::Drop => return,
    };
    write_stderr(&format_line(settings, now, level, comp, ev, fields, suppressed));
}

/// Log an event that is never sampled: lifecycle transitions, which are rare by nature.
pub fn emit_always(level: Level, comp: &str, ev: &str, fields: &[Field<'_>]) {
    let settings = settings();
    if level >= settings.min_level {
        write_stderr(&format_line(settings, now_ms(), level, comp, ev, fields, 0));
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
        write_stderr(&format_line(settings, now_ms(), Level::Info, comp, "trace", &[("msg", V::Str(msg))], 0));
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
    let line = format_line(settings, now_ms(), Level::Info, comp, ev, fields, 0);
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

/// `warn!`-style free text through the legacy path, keyed by the call site: `obs_msg!(Level::Info, "api", "fmt {}", x)`.
#[macro_export]
macro_rules! obs_msg {
    ($level:expr, $comp:expr, $($arg:tt)*) => {{
        $crate::emit_msg($level, $comp, concat!(file!(), ":", line!()), &::std::format!($($arg)*));
    }};
}

/// A request id: `req-` + milliseconds since the epoch in hex + a per-process counter. Sorts by time, never repeats in
/// a process, and does not repeat across restarts (the clock moved on).
pub fn new_request_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    format!("req-{:x}-{:03x}", now_ms(), COUNTER.fetch_add(1, Ordering::Relaxed) & 0xfff)
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: Settings = Settings { min_level: Level::Info, format: Format::Json, debug: false, legacy: false };
    const TEXT: Settings = Settings { min_level: Level::Info, format: Format::Text, debug: false, legacy: false };
    const DEBUG: Settings = Settings { min_level: Level::Debug, format: Format::Json, debug: true, legacy: false };

    #[test]
    fn a_line_is_one_json_object_with_the_fixed_prefix() {
        let line = format_line(
            &JSON,
            1_793_613_072_345,
            Level::Warn,
            "supervisor",
            "engine_exit",
            &[("code", 137u32.into()), ("reason", "signal 9".into()), ("restart", true.into()), ("ratio", 0.5f64.into()), ("gone", V::Null)],
            0,
        );
        assert!(line.starts_with("{\"ts\":\"20") && line.ends_with('}') && !line.contains('\n'), "{line}");
        assert!(line.contains("\"lvl\":\"warn\",\"comp\":\"supervisor\",\"ev\":\"engine_exit\""), "{line}");
        assert!(line.contains("\"code\":137,\"reason\":\"signal 9\",\"restart\":true,\"ratio\":0.5,\"gone\":null"), "{line}");
    }

    #[test]
    fn strings_are_escaped_and_non_finite_numbers_become_null() {
        let line = format_line(&JSON, 0, Level::Info, "api", "x", &[("msg", "a\"b\\c\nd\u{1}".into()), ("nan", f64::NAN.into())], 0);
        assert!(line.contains(r#""msg":"a\"b\\c\nd\u0001""#), "{line}");
        assert!(line.contains("\"nan\":null"), "{line}");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn the_text_format_is_key_value() {
        let line = format_line(&TEXT, 0, Level::Info, "api", "request", &[("rid", "req-1".into()), ("msg", "two words".into()), ("n", 5u64.into())], 3);
        assert_eq!(line, "1970-01-01T00:00:00.000Z INFO  api request rid=req-1 msg=\"two words\" n=5 suppressed=3");
    }

    #[test]
    fn prompt_and_completion_text_never_appear() {
        let secret_prompt = "please refactor the payment module for customer 4417-XYZ";
        let line = format_line(
            &JSON,
            0,
            Level::Info,
            "api",
            "request",
            &[
                ("prompt", secret_prompt.into()),
                ("completion", "sure, here is the code".into()),
                ("content", "hello".into()),
                ("output_text", "answer text".into()),
                ("tool_arguments", "{\"cmd\":\"rm -rf\"}".into()),
                ("ptok", 12u64.into()),
            ],
            0,
        );
        for leaked in ["payment", "4417", "sure, here", "hello", "answer text", "rm -rf"] {
            assert!(!line.contains(leaked), "{leaked} leaked: {line}");
        }
        assert!(line.contains("\"prompt\":\"[redacted]\"") && line.contains("\"ptok\":12"), "{line}");
        assert!(!line.contains("prompt_len"), "lengths are a debug opt-in: {line}");
    }

    #[test]
    fn the_debug_opt_in_adds_lengths_only() {
        let line = format_line(&DEBUG, 0, Level::Debug, "api", "x", &[("prompt", "0123456789".into())], 0);
        assert!(line.contains("\"prompt_len\":10") && line.contains("\"prompt\":\"[redacted]\"") && !line.contains("0123456789"), "{line}");
    }

    #[test]
    fn credentials_never_appear_under_any_key() {
        register_secret("sk-live-0123456789abcdefghijklmnop");
        let line = format_line(
            &JSON,
            0,
            Level::Error,
            "api",
            "auth",
            &[
                ("api_key", "sk-live-0123456789abcdefghijklmnop".into()),
                ("authorization", "Bearer abc".into()),
                ("note", "header was Bearer tokentokentoken123".into()),
                ("msg", "loaded key sk-live-0123456789abcdefghijklmnop from file".into()),
                ("hf_token", "hf_whatever".into()),
            ],
            0,
        );
        for leaked in ["sk-live", "abc\"", "tokentokentoken123", "hf_whatever", "0123456789abcdefghijklmnop"] {
            assert!(!line.contains(leaked), "{leaked} leaked: {line}");
        }
    }

    #[test]
    fn values_and_lines_are_bounded() {
        let long = "x ".repeat(2000);
        let line = format_line(&JSON, 0, Level::Info, "api", "x", &[("msg", long.as_str().into()), ("a", 1u64.into())], 0);
        assert!(line.len() < MAX_LINE, "{}", line.len());
        assert!(line.contains('~'));
        let many: Vec<(String, u64)> = (0..400).map(|i| (format!("f{i}"), u64::MAX)).collect();
        let fields: Vec<Field<'_>> = many.iter().map(|(k, v)| (k.as_str(), V::UInt(*v))).collect();
        let line = format_line(&JSON, 0, Level::Info, "api", "x", &fields, 0);
        assert!(line.len() <= MAX_LINE && line.contains("\"trunc\":true"), "{}", line.len());
    }

    #[test]
    fn settings_come_from_the_environment() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned())
        };
        // by hand into a file: the plain lines the lab scripts read; on a terminal: key=value text, sampled
        let s = Settings::from_env(env(&[]), false);
        assert_eq!((s.min_level, s.format, s.debug, s.legacy), (Level::Info, Format::Text, false, true));
        let s = Settings::from_env(env(&[]), true);
        assert_eq!((s.format, s.legacy), (Format::Text, false));
        // under `leleka run`: JSON lines, never legacy
        let s = Settings::from_env(env(&[("LELEKA_LOG_FORMAT", "json"), ("LELEKA_LOG_LEVEL", "warn")]), false);
        assert_eq!((s.min_level, s.format, s.legacy), (Level::Warn, Format::Json, false));
        let s = Settings::from_env(env(&[("LELEKA_LOG_FORMAT", "text")]), false);
        assert_eq!((s.format, s.legacy), (Format::Text, false));
        let s = Settings::from_env(env(&[("LELEKA_LOG_FORMAT", "json"), ("LELEKA_LOG_LEGACY", "1")]), false);
        assert!(s.legacy);
        let s = Settings::from_env(env(&[("LELEKA_LOG_DEBUG", "1"), ("LELEKA_LOG_LEVEL", "error")]), false);
        assert_eq!((s.min_level, s.debug), (Level::Debug, true));
    }

    #[test]
    fn request_ids_are_unique_and_ordered() {
        let a = new_request_id();
        let b = new_request_id();
        assert_ne!(a, b);
        assert!(a.starts_with("req-") && a.len() < 24, "{a}");
    }

    #[test]
    fn the_file_sink_appends_whole_lines_and_survives_truncation() {
        let dir = std::env::temp_dir().join(format!("leleka-obs-sink-{}", std::process::id()));
        let path = dir.join("requests.log");
        let sink = FileSink::new(&path);
        assert!(sink.write_line("{\"a\":1}") > 0);
        assert!(sink.write_line("{\"a\":2}") > 0);
        // the supervisor copy-truncates in place; an O_APPEND writer continues at the new end
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(0).unwrap();
        assert!(sink.write_line("{\"a\":3}") > 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\":3}\n");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
