//! Log levels and settings (LELEKA_LOG_* environment), conversion of values into log fields, and the pure line
//! formatter: redaction and capping of fields, then one JSON or text event line.

use std::fmt::Write as _;
use super::{
    Field, Format, IsTerminal, KeyClass, Level, MAX_LINE, MAX_MSG, MAX_VALUE, Rendered, SETTINGS, Settings, V,
    classify_key, format_utc_ms, redact,
};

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

impl Settings {
    pub fn from_env(get: impl Fn(&str) -> Option<String>, stderr_is_terminal: bool) -> Settings {
        let debug = get("LELEKA_LOG_DEBUG").is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
        let min_level = if debug {
            Level::Debug
        } else {
            get("LELEKA_LOG_LEVEL").and_then(|v| Level::parse(&v)).unwrap_or(Level::Info)
        };
        // `leleka run` sets LELEKA_LOG_FORMAT=json for its children. A process started by hand keeps the plain
        // lines the lab scripts parse (legacy) when its standard error is a file, and writes key=value text on a
        // terminal.
        let (format, legacy) = match get("LELEKA_LOG_FORMAT").as_deref().map(str::trim) {
            Some("json") => (Format::Json, false),
            Some("text") => (Format::Text, false),
            Some("legacy") => (Format::Text, true),
            _ => (Format::Text, !stderr_is_terminal),
        };
        let legacy =
            legacy || get("LELEKA_LOG_LEGACY").is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
        Settings { min_level, format, debug, legacy }
    }
}

/// `LELEKA_REQUEST_LOG`: the file that receives a copy of every request line, when the operator names one.
pub(super) fn request_log_path() -> Option<std::ffi::OsString> {
    std::env::var_os("LELEKA_REQUEST_LOG").filter(|path| !path.is_empty())
}

pub fn settings() -> &'static Settings {
    SETTINGS.get_or_init(|| Settings::from_env(|name| std::env::var(name).ok(), std::io::stderr().is_terminal()))
}

pub(super) fn json_string(text: &str, out: &mut String) {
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

pub(super) fn clean_key(key: &str) -> String {
    key.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c.to_ascii_lowercase() } else { '_' }).collect()
}

/// One field after redaction and capping. A text-class string becomes `[redacted]`, and with the debug opt-in an extra
/// `<key>_len` number; a credential becomes `[redacted]`.
pub(super) fn render_fields(settings: &Settings, fields: &[Field<'_>]) -> Vec<(String, Rendered)> {
    let mut out = Vec::with_capacity(fields.len() + 1);
    for (key, value) in fields {
        let key = clean_key(key);
        match *value {
            V::Str(text) => render_str(settings, key, text, &mut out),
            V::Int(n) => out.push((key, Rendered::Raw(n.to_string()))),
            V::UInt(n) => out.push((key, Rendered::Raw(n.to_string()))),
            V::Float(f) if f.is_finite() => out.push((key, Rendered::Raw(format!("{f}")))),
            V::Float(_) | V::Null => out.push((key, Rendered::Raw("null".to_owned()))),
            V::Bool(b) => out.push((key, Rendered::Raw(b.to_string()))),
        }
    }
    out
}

/// A string field: redacted by its key class, else scrubbed and capped (a `~` marks the cut).
fn render_str(settings: &Settings, key: String, text: &str, out: &mut Vec<(String, Rendered)>) {
    match classify_key(&key) {
        KeyClass::Secret => out.push((key, Rendered::Str(redact::MARK.to_owned()))),
        KeyClass::Text => {
            if settings.debug {
                out.push((format!("{key}_len"), Rendered::Raw(text.len().to_string())));
            }
            out.push((key, Rendered::Str(redact::MARK.to_owned())));
        }
        KeyClass::Plain => {
            let limit = if key == "msg" { MAX_MSG } else { MAX_VALUE };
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

/// What names one event line: when it happened, how severe it is, who emitted it and what happened.
#[derive(Clone, Copy, Debug)]
pub struct EventHead<'a> {
    pub ts_ms: u64,
    pub level: Level,
    pub comp: &'a str,
    pub ev: &'a str,
}

/// The line for one event (no trailing newline). Pure: the clock and the settings are arguments.
pub fn format_line(settings: &Settings, head: EventHead<'_>, fields: &[Field<'_>], suppressed: u64) -> String {
    let EventHead { ts_ms, level, comp, ev } = head;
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
        if line.len() <= MAX_LINE || rendered.is_empty() || !shrink(&mut rendered, &mut truncated) {
            return line;
        }
    }
}

/// Too long: drop fields from the end, behind a `trunc` marker that stays last. False when nothing more can go.
fn shrink(rendered: &mut Vec<(String, Rendered)>, truncated: &mut bool) -> bool {
    if *truncated {
        if rendered.len() < 2 {
            return false;
        }
        let index = rendered.len() - 2;
        rendered.remove(index);
    } else {
        *truncated = true;
        rendered.pop();
        rendered.push(("trunc".to_owned(), Rendered::Raw("true".to_owned())));
    }
    true
}

pub(super) fn clean_key_dash(text: &str) -> String {
    text.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' { c } else { '_' }).collect()
}

pub(super) fn json_line(ts_ms: u64, level: Level, comp: &str, ev: &str, fields: &[(String, Rendered)]) -> String {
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

pub(super) fn text_line(ts_ms: u64, level: Level, comp: &str, ev: &str, fields: &[(String, Rendered)]) -> String {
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
