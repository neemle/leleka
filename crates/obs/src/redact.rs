//! What must never reach a log: prompt and completion text, credentials.
//!
//! Two independent nets. By *key*: a string value filed under a name that holds user text or a credential is replaced
//! (by its length when the debug opt-in is on, else by a marker). By *value*: every string, whatever its key, is
//! scrubbed of the secrets this process registered (the API key, the internal tokens), of `Bearer ...` and
//! `Authorization: ...` text, of well-known token shapes (`sk-`, `hf_`, `ghp_`, JWTs, AWS key ids), of `secret=...`
//! style query parameters and URL credentials, and of any long random-looking alphanumeric run.
use std::borrow::Cow;
use std::sync::RwLock;

pub const MARK: &str = "[redacted]";

/// Key segments (split at `_`, `-`, `.`) whose string value is user text.
const TEXT_SEGMENTS: &[&str] = &[
    "prompt",
    "completion",
    "completions",
    "content",
    "text",
    "body",
    "messages",
    "instructions",
    "reasoning",
    "arguments",
    "input",
    "output",
    "response",
    "query",
    "transcript",
    "stdout",
    "diff",
    "code",
];
/// Key segments whose string value is a credential.
const SECRET_SEGMENTS: &[&str] = &[
    "password",
    "passwd",
    "secret",
    "authorization",
    "bearer",
    "cookie",
    "apikey",
    "credential",
    "credentials",
    "passphrase",
    "auth",
];

fn segments(key: &str) -> impl Iterator<Item = String> + '_ {
    key.split(['_', '-', '.']).map(str::to_ascii_lowercase)
}

/// How a key's string value is treated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyClass {
    Plain,
    /// User text: never logged; its length may be (debug opt-in).
    Text,
    /// A credential: never logged, not even its length.
    Secret,
}

pub fn classify_key(key: &str) -> KeyClass {
    let lower = key.to_ascii_lowercase();
    if lower == "key"
        || lower == "token"
        || lower.ends_with("_token")
        || lower.ends_with("_key") && !lower.ends_with("cache_key")
    {
        return KeyClass::Secret;
    }
    let mut class = KeyClass::Plain;
    for segment in segments(key) {
        if SECRET_SEGMENTS.contains(&segment.as_str()) {
            return KeyClass::Secret;
        }
        if TEXT_SEGMENTS.contains(&segment.as_str()) {
            class = KeyClass::Text;
        }
    }
    class
}

static SECRETS: RwLock<Vec<String>> = RwLock::new(Vec::new());

/// Remember a secret so that no log line can ever contain it verbatim. Values shorter than 8 bytes are ignored (too
/// short to be a credential and too likely to match ordinary text).
pub fn register_secret(value: &str) {
    let value = value.trim();
    if value.len() < 8 {
        return;
    }
    if let Ok(mut secrets) = SECRETS.write()
        && !secrets.iter().any(|s| s == value)
        && secrets.len() < 64
    {
        secrets.push(value.to_owned());
    }
}

fn is_hex(run: &str) -> bool {
    run.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

/// Known credential prefixes: the run (letters, digits, `_`, `-`) that starts with one is a token.
const TOKEN_PREFIXES: &[(&str, usize)] = &[
    ("sk-", 16),
    ("sk_", 16),
    ("hf_", 16),
    ("ghp_", 16),
    ("gho_", 16),
    ("github_pat_", 16),
    ("xoxb-", 12),
    ("xoxp-", 12),
    ("AKIA", 16),
    ("eyJ", 20),
];

/// Names that mark `name=value` / `name":"value` text as a credential; the value runs to the next separator.
const NAMES: &[&str] =
    &["token", "secret", "password", "passwd", "api_key", "apikey", "api-key", "access_key", "authorization", "key"];

/// Bytes after a credential name that open its value: `=`, `":"` or `": "` (JSON); 0 when none does.
fn separator_len(rest: &[u8]) -> usize {
    if rest.starts_with(b"=") {
        1
    } else if rest.starts_with(b"\":\"") {
        3
    } else if rest.starts_with(b"\": \"") {
        4
    } else {
        0
    }
}

/// Where the value of a credential-looking `name=` starting at `i` begins, if one does.
fn named_value_start(lower: &str, bytes: &[u8], i: usize) -> Option<usize> {
    if i != 0 && word_char(bytes[i - 1]) {
        return None;
    }
    NAMES.iter().find_map(|name| {
        let after = i + name.len();
        // Compared as bytes: `i` visits every byte, also the ones inside a multibyte character, where a `str` cannot
        // be sliced. The names are ASCII, so a match starts on a character boundary.
        let skip = if lower.as_bytes()[i..].starts_with(name.as_bytes()) { separator_len(&bytes[after..]) } else { 0 };
        (skip > 0).then_some(after + skip)
    })
}

/// Where the value that starts at `start` ends: the next separator, or the end of the text.
fn named_value_end(bytes: &[u8], start: usize) -> usize {
    bytes[start..]
        .iter()
        .position(|&b| matches!(b, b'&' | b' ' | b'"' | b'\'' | b',' | b';' | b'\n' | b'\r' | b'}' | b')'))
        .map_or(bytes.len(), |n| start + n)
}

fn scrub_named_values(text: &str, out: &mut String) -> bool {
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let (mut changed, mut i, mut last) = (false, 0, 0);
    while i < bytes.len() {
        if let Some(value_start) = named_value_start(&lower, bytes, i) {
            let value_end = named_value_end(bytes, value_start);
            if value_end > value_start {
                out.push_str(&text[last..value_start]);
                out.push_str(MARK);
                (last, i, changed) = (value_end, value_end, true);
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[last..]);
    changed
}

/// Copies a text while swapping spans for the marker; hands the original back when no span was cut.
struct Cutter<'a> {
    text: &'a str,
    out: String,
    last: usize,
    changed: bool,
}

impl<'a> Cutter<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, out: String::new(), last: 0, changed: false }
    }

    /// Keep the text up to `start`, then `sep` and the marker; resume at `end`.
    fn cut(&mut self, start: usize, sep: &str, end: usize) {
        self.out.push_str(&self.text[self.last..start]);
        self.out.push_str(sep);
        self.out.push_str(MARK);
        self.last = end;
        self.changed = true;
    }

    fn finish(mut self) -> Cow<'a, str> {
        if !self.changed {
            return Cow::Borrowed(self.text);
        }
        self.out.push_str(&self.text[self.last..]);
        Cow::Owned(self.out)
    }
}

/// `Bearer <token>` at `i`: (where the token starts, "", where it ends).
fn bearer_hit(text: &str, lower: &str, i: usize) -> Option<(usize, &'static str, usize)> {
    if !lower[i..].starts_with("bearer ") || (i != 0 && word_char(text.as_bytes()[i - 1])) {
        return None;
    }
    let start = i + 7;
    let stops = |&b: &u8| matches!(b, b' ' | b'"' | b'\'' | b',' | b';' | b'\n' | b'\r');
    let end = text.as_bytes()[start..].iter().position(stops).map_or(text.len(), |n| start + n);
    Some((start, "", end))
}

/// `Authorization: <value>` at `i`: (where the value starts, " ", end of the line).
fn header_hit(text: &str, lower: &str, i: usize) -> Option<(usize, &'static str, usize)> {
    if !lower[i..].starts_with("authorization:") {
        return None;
    }
    let start = i + "authorization:".len();
    let end = text[start..].find(['\n', '\r']).map_or(text.len(), |n| start + n);
    Some((start, " ", end))
}

fn scrub_authorization(text: &str) -> Cow<'_, str> {
    let lower = text.to_ascii_lowercase();
    let mut cutter = Cutter::new(text);
    let mut i = 0;
    while i < text.len() {
        i = match bearer_hit(text, &lower, i).or_else(|| header_hit(text, &lower, i)) {
            Some((start, sep, end)) => {
                cutter.cut(start, sep, end);
                end
            }
            None => i + text[i..].chars().next().map_or(1, char::len_utf8),
        };
    }
    cutter.finish()
}

fn scrub_url_credentials(text: &str) -> Cow<'_, str> {
    let mut out = String::new();
    let mut rest = text;
    let mut changed = false;
    while let Some(at) = rest.find("://") {
        let after = at + 3;
        let authority_end = rest[after..].find(['/', '?', '#', ' ', '"']).map_or(rest.len(), |n| after + n);
        let authority = &rest[after..authority_end];
        if let Some(at_sign) = authority.rfind('@') {
            out.push_str(&rest[..after]);
            out.push_str(MARK);
            out.push_str(&authority[at_sign..]);
            rest = &rest[authority_end..];
            changed = true;
        } else {
            out.push_str(&rest[..authority_end]);
            rest = &rest[authority_end..];
        }
    }
    if !changed {
        return Cow::Borrowed(text);
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// End of the alphanumeric run that starts at `start`.
fn alnum_end(bytes: &[u8], start: usize) -> usize {
    bytes[start..].iter().position(|&b| !word_char(b)).map_or(bytes.len(), |n| start + n)
}

/// End of the run at `from` once `_` and `-` count too (for the prefix rules only).
fn prefix_run_end(bytes: &[u8], from: usize) -> usize {
    let part = |&b: &u8| word_char(b) || b == b'_' || b == b'-';
    bytes[from..].iter().position(|b| !part(b)).map_or(bytes.len(), |n| from + n)
}

/// A long run that starts with a known credential prefix and does not continue a longer word.
fn token_by_prefix(long_run: &str, starts_word: bool) -> bool {
    let known = |(prefix, min): &(&str, usize)| long_run.starts_with(prefix) && long_run.len() >= prefix.len() + min;
    starts_word && TOKEN_PREFIXES.iter().any(known)
}

/// A long mixed letters-and-digits run that is not the shape of a 40 or 64 digit hex digest.
fn random_run(alnum: &str) -> bool {
    let digest_shape = is_hex(alnum) && matches!(alnum.len(), 40 | 64);
    alnum.len() >= 32
        && !digest_shape
        && alnum.bytes().any(|b| b.is_ascii_digit())
        && alnum.bytes().any(|b| b.is_ascii_alphabetic())
}

fn scrub_runs(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut cutter = Cutter::new(text);
    let mut i = 0;
    while i < bytes.len() {
        if !word_char(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        i = alnum_end(bytes, start);
        let end = prefix_run_end(bytes, i);
        if token_by_prefix(&text[start..end], start == 0 || !word_char(bytes[start - 1])) {
            cutter.cut(start, "", end);
            i = end;
        } else if random_run(&text[start..i]) {
            cutter.cut(start, "", i);
        }
    }
    cutter.finish()
}

/// The value-based net applied to every string a log line carries.
pub fn scrub(text: &str) -> Cow<'_, str> {
    let mut current: Cow<'_, str> = Cow::Borrowed(text);
    if let Ok(secrets) = SECRETS.read() {
        for secret in secrets.iter() {
            if current.contains(secret.as_str()) {
                current = Cow::Owned(current.replace(secret.as_str(), MARK));
            }
        }
    }
    let step = scrub_authorization(&current).into_owned();
    let step = match scrub_url_credentials(&step) {
        Cow::Borrowed(_) => step,
        Cow::Owned(changed) => changed,
    };
    let mut named = String::with_capacity(step.len());
    let named_changed = scrub_named_values(&step, &mut named);
    let step = if named_changed { named } else { step };
    let step = scrub_runs(&step).into_owned();
    if step == current.as_ref() { current } else { Cow::Owned(step) }
}

/// Cap a string at `max` bytes on a character boundary.
pub fn clip(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
mod tests;
