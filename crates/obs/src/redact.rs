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

fn scrub_named_values(text: &str, out: &mut String) -> bool {
    // `name=value` / `name":"value` for credential-looking names; the value runs to the next separator.
    const NAMES: &[&str] = &[
        "token",
        "secret",
        "password",
        "passwd",
        "api_key",
        "apikey",
        "api-key",
        "access_key",
        "authorization",
        "key",
    ];
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut changed = false;
    let mut i = 0;
    let mut last = 0;
    while i < bytes.len() {
        let mut matched = None;
        if i == 0 || !word_char(bytes[i - 1]) {
            for name in NAMES {
                if lower[i..].starts_with(name) {
                    let after = i + name.len();
                    let rest = &bytes[after..];
                    // =, :, "=" or "\":\"" (JSON) after the name
                    let skip = if rest.starts_with(b"=") {
                        1
                    } else if rest.starts_with(b"\":\"") {
                        3
                    } else if rest.starts_with(b"\": \"") {
                        4
                    } else {
                        0
                    };
                    if skip > 0 {
                        matched = Some(after + skip);
                        break;
                    }
                }
            }
        }
        if let Some(value_start) = matched {
            let value_end = bytes[value_start..]
                .iter()
                .position(|&b| matches!(b, b'&' | b' ' | b'"' | b'\'' | b',' | b';' | b'\n' | b'\r' | b'}' | b')'))
                .map_or(bytes.len(), |n| value_start + n);
            if value_end > value_start {
                out.push_str(&text[last..value_start]);
                out.push_str(MARK);
                last = value_end;
                i = value_end;
                changed = true;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[last..]);
    changed
}

fn scrub_authorization(text: &str) -> Cow<'_, str> {
    let lower = text.to_ascii_lowercase();
    let mut out = String::new();
    let mut last = 0;
    let mut i = 0;
    let mut changed = false;
    while i < text.len() {
        if lower[i..].starts_with("bearer ") && (i == 0 || !word_char(text.as_bytes()[i - 1])) {
            let start = i + 7;
            let end = text.as_bytes()[start..]
                .iter()
                .position(|&b| matches!(b, b' ' | b'"' | b'\'' | b',' | b';' | b'\n' | b'\r'))
                .map_or(text.len(), |n| start + n);
            out.push_str(&text[last..start]);
            out.push_str(MARK);
            last = end;
            i = end;
            changed = true;
        } else if lower[i..].starts_with("authorization:") {
            let start = i + "authorization:".len();
            let end = text[start..].find(['\n', '\r']).map_or(text.len(), |n| start + n);
            out.push_str(&text[last..start]);
            out.push(' ');
            out.push_str(MARK);
            last = end;
            i = end;
            changed = true;
        } else {
            i += text[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    if !changed {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[last..]);
    Cow::Owned(out)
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

fn scrub_runs(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut out = String::new();
    let mut last = 0;
    let mut i = 0;
    let mut changed = false;
    while i < bytes.len() {
        if !word_char(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (word_char(bytes[i])) {
            i += 1;
        }
        // extend over `_` and `-` for the prefix rules only
        let mut end = i;
        while end < bytes.len() && (word_char(bytes[end]) || bytes[end] == b'_' || bytes[end] == b'-') {
            end += 1;
        }
        let long_run = &text[start..end];
        let alnum = &text[start..i];
        let token_by_prefix = TOKEN_PREFIXES
            .iter()
            .any(|(prefix, min)| long_run.starts_with(prefix) && long_run.len() >= prefix.len() + min)
            && (start == 0 || !word_char(bytes[start - 1]));
        let digest_shape = is_hex(alnum) && matches!(alnum.len(), 40 | 64);
        let random_run = alnum.len() >= 32
            && !digest_shape
            && alnum.bytes().any(|b| b.is_ascii_digit())
            && alnum.bytes().any(|b| b.is_ascii_alphabetic());
        if token_by_prefix {
            out.push_str(&text[last..start]);
            out.push_str(MARK);
            last = end;
            i = end;
            changed = true;
        } else if random_run {
            out.push_str(&text[last..start]);
            out.push_str(MARK);
            last = i;
            changed = true;
        }
    }
    if !changed {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[last..]);
    Cow::Owned(out)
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
