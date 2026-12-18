//! The page's own script, checked against the data the server actually sends.
//!
//! The page is one file of JavaScript with no library and no build step, so nothing type-checks it: a function
//! it forgot to define, a field it reads under a name the server never sends, or a spec table written in a
//! shape the drawing code does not accept throws in the browser and leaves a panel empty. These tests read the
//! script as text and hold it to the same contract the rest of the module is held to.
use std::collections::BTreeSet;

use serde_json::Value;

use crate::status_page::{Sample, page, snapshot};

/// The text between the page's `<script>` tags: its own code, not its markup or its style.
fn script() -> String {
    let opened = page::HTML.find("<script>").expect("the page has a script") + "<script>".len();
    let closed = page::HTML[opened..].find("</script>").expect("the script is closed") + opened;
    page::HTML[opened..closed].to_owned()
}

/// The identifier that ends just before `at`, and the character in front of it (nothing at the start of the
/// script). An empty name means the `(` is not a call: `if (`, `new Date(`, a word, or a space.
fn name_before(text: &str, at: usize) -> (String, Option<char>) {
    let bytes = text.as_bytes();
    let mut start = at;
    while start > 0 && matches!(bytes[start - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$') {
        start -= 1;
    }
    let before = if start > 0 { Some(bytes[start - 1] as char) } else { None };
    (text[start..at].to_owned(), before)
}

/// What the page defines: every `function NAME` and every `var NAME`.
fn defined(text: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for keyword in ["function ", "var "] {
        for (at, _) in text.match_indices(keyword) {
            let rest = &text[at + keyword.len()..];
            let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$')).unwrap_or(rest.len());
            if end > 0 {
                names.insert(rest[..end].to_owned());
            }
        }
    }
    names
}

/// The words that come before a `(` without being a function the page wrote.
const NOT_A_CALL: &[&str] = &[
    "if", "for", "while", "switch", "catch", "return", "typeof", "function", "new", "do", "else", "void", "in", "of",
    "var",
];

/// What the browser provides. The page calls no other host function: it fetches nothing and imports nothing.
const HOST: &[&str] = &[
    "getComputedStyle",
    "setInterval",
    "setTimeout",
    "clearInterval",
    "clearTimeout",
    "isFinite",
    "isNaN",
    "parseInt",
    "parseFloat",
    "WebSocket",
    "Number",
    "String",
    "Boolean",
    "Array",
    "Object",
    "Date",
    "Math",
    "JSON",
    "RegExp",
    "Error",
    "encodeURIComponent",
    "decodeURIComponent",
];

/// Every call in the page names a function the page defines or a function the browser gives it. A name that
/// is neither is a `ReferenceError` in the browser and an empty panel on the screen.
#[test]
fn the_page_calls_only_functions_it_defines() {
    let text = script();
    let own = defined(&text);
    let mut missing: Vec<String> = Vec::new();
    for (at, _) in text.match_indices('(') {
        let (name, before) = name_before(&text, at);
        if name.is_empty()
            || before == Some('.')
            || NOT_A_CALL.contains(&name.as_str())
            || HOST.contains(&name.as_str())
        {
            continue;
        }
        if !own.contains(&name) && !missing.contains(&name) {
            missing.push(name);
        }
    }
    assert!(missing.is_empty(), "the page calls functions it never defines: {missing:?}");
    assert!(own.contains("nowMs"), "the page must say where its own clock comes from");
}

/// The fields read off a value named `owner`: `s.phase`, `header.uptime_s`, ... A dot that follows another dot
/// belongs to the outer value, not to this one.
fn fields_of(text: &str, owner: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut found = BTreeSet::new();
    for (at, _) in text.match_indices('.') {
        let (name, before) = name_before(text, at);
        if name != owner || before == Some('.') {
            continue;
        }
        let mut end = at + 1;
        while end < bytes.len() && matches!(bytes[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_') {
            end += 1;
        }
        if end > at + 1 {
            found.insert(text[at + 1..end].to_owned());
        }
    }
    found
}

/// The first `'...'` at or after `from`.
fn quoted_after(text: &str, from: usize) -> Option<String> {
    let opened = text[from..].find('\'')? + from + 1;
    let closed = text[opened..].find('\'')? + opened;
    Some(text[opened..closed].to_owned())
}

/// The balanced `[...]` that starts at `from`.
fn group(text: &str, from: usize) -> Option<String> {
    let mut depth = 0usize;
    for (offset, byte) in text[from..].bytes().enumerate() {
        match byte {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[from..=from + offset].to_owned());
                }
            }
            _ => {}
        }
    }
    None
}

/// The keys the page's chart, tile and memory specs name as data: `k:`, `max:`, `of:`, `total:`, and the first
/// string of every element of `lines:`, `free:` and `stack:`.
fn spec_keys(text: &str) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    for prefix in ["k: ", "max: ", "of: ", "total: "] {
        for (at, _) in text.match_indices(prefix) {
            if let Some(key) = quoted_after(text, at + prefix.len()) {
                keys.insert(key);
            }
        }
    }
    for prefix in ["lines: [", "free: [", "stack: ["] {
        for (at, _) in text.match_indices(prefix) {
            let Some(list) = group(text, at + prefix.len() - 1) else { continue };
            for (inner, _) in list.match_indices("[") {
                if let Some(key) = quoted_after(&list, inner + 1) {
                    keys.insert(key);
                }
            }
        }
    }
    keys
}

/// The list with every quoted word blanked out, byte for byte, so a comma inside a name is not read as a
/// separator and every offset still points at the same byte of the original.
fn flatten(list: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(list.len());
    let mut quoted = false;
    for byte in list.bytes() {
        if byte == b'\'' {
            quoted = !quoted;
        }
        out.push(if quoted && byte != b'\'' { b' ' } else { byte });
    }
    out
}

/// The top-level elements of a `[...]` group: the pieces between the commas that are inside neither a word nor
/// a nested list.
fn elements(list: &str) -> Vec<String> {
    let flat = flatten(list);
    let mut out: Vec<String> = Vec::new();
    let (mut depth, mut start) = (0i32, 1usize);
    for (at, byte) in flat.iter().enumerate().skip(1) {
        match byte {
            b'[' => depth += 1,
            // The bracket that closes this very list: everything after it belongs to the caller.
            b']' if depth == 0 => {
                out.push(list[start..at].trim().to_owned());
                break;
            }
            b']' => depth -= 1,
            b',' if depth == 0 => {
                out.push(list[start..at].trim().to_owned());
                start = at + 1;
            }
            _ => {}
        }
    }
    out
}

/// Every `owner.field` the page reads is a key of the document the server sends for that value.
fn assert_fields(text: &str, owner: &str, document: &Value, what: &str) {
    for field in fields_of(text, owner) {
        assert!(
            document.get(field.as_str()).is_some(),
            "the page reads {what} field {field}, which the server never sends"
        );
    }
}

/// One finished request, as the page's table sees it.
fn one_row() -> Value {
    serde_json::to_value(crate::request_log::rows::Row {
        at_ms: 0,
        outcome: crate::request_log::rows::Outcome::Stop,
        error_class: crate::request_log::rows::ErrorClass::None,
        prompt_tokens: None,
        cached_tokens: None,
        output_tokens: None,
        queue_ms: None,
        ttft_ms: None,
        prefill_tps: None,
        decode_tps: None,
        total_ms: 0,
        restart: false,
    })
    .expect("a row serializes")
}

/// Every field and every spec key the page reads is one the server sends. This is the test that keeps a renamed
/// snapshot field from becoming a panel of dashes, and a mistyped spec key from becoming an empty chart.
#[tokio::test]
async fn every_field_the_page_reads_is_one_the_server_sends() {
    let text = script();
    let sample = serde_json::to_value(Sample::default()).expect("a sample serializes");
    let header =
        serde_json::to_value(snapshot::header(&crate::app::AppState::default()).await).expect("a header serializes");
    let disk = serde_json::to_value(crate::status_page::Disk::default()).expect("a disk walk serializes");
    let cores =
        serde_json::to_value(super::super::ring::CoreRow { at_ms: 0, load: Vec::new() }).expect("a row serializes");
    for (owner, document, what) in [
        ("s", &sample, "sample"),
        ("h", &header, "header"),
        ("header", &header, "header"),
        ("y", &header["system"], "system"),
        ("f", &header["flags"], "engine flag"),
        ("d", &disk, "disk"),
        ("r", &one_row(), "request"),
        ("row", &cores, "heat-strip"),
        ("best", &cores, "heat-strip"),
    ] {
        assert_fields(&text, owner, document, what);
    }
    for key in spec_keys(&text) {
        assert!(sample.get(key.as_str()).is_some(), "a chart or tile spec names {key}, which is not in a sample");
    }
}

/// A memory segment is `[key, name, colour]` and every stack names its free part `[key, name]`: that is the
/// shape the drawing code reads, and a spec in any other shape throws in the browser and leaves the panel empty.
#[test]
fn every_memory_segment_names_its_key_its_name_and_its_colour() {
    let text = script();
    let mut stacks = 0;
    for (at, _) in text.match_indices("stack: [") {
        let list = group(&text, at + "stack: ".len()).expect("a stack list that never closes");
        for entry in elements(&list) {
            let parts = elements(&entry);
            assert_eq!(parts.len(), 3, "a memory segment is [key, name, colour], not {entry}");
            let words = parts[0].starts_with('\'') && parts[1].starts_with('\'');
            assert!(words, "the key and the name of a segment are words: {entry}");
            let colour = parts[2].parse::<usize>().unwrap_or(99);
            assert!(colour < 5, "the colour classes are 0 to 4: {entry}");
        }
        stacks += 1;
    }
    assert_eq!(stacks, 2, "the memory panel draws the GPU stack and the host stack");
    let mut frees = 0;
    for (at, _) in text.match_indices("free: [") {
        let list = group(&text, at + "free: ".len()).expect("a free list that never closes");
        assert_eq!(elements(&list).len(), 2, "the free part of a stack is [key, name]");
        frees += 1;
    }
    assert_eq!(frees, stacks, "every stack names its free part");
}
