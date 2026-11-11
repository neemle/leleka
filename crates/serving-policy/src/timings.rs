//! One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's
//! own clock: `request_timings` of `serve/server.py`.
//!
//! `prompt_n` is what was read, `cache_n` what the conversation cache already held. Rounding is
//! Python's `round(x, n)`: the exactly rounded decimal of the binary value, ties to even.

use serde_json::{Map, Value};

/// The engine's `DONE` figures for one request (`StrataEngine.last`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Last {
    pub prompt_tokens: u64,
    /// The engine's own count of generated tokens (0 = not reported).
    pub generated: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub reused: Option<u64>,
    pub drafts_offered: Option<u64>,
    pub drafts_accepted: Option<u64>,
}

/// Python's `round(x, digits)` for finite `x`.
pub fn py_round(x: f64, digits: usize) -> f64 {
    format!("{x:.digits$}").parse().unwrap_or(x)
}

fn rounded(x: f64, digits: usize) -> Value {
    Value::from(py_round(x, digits))
}

/// `value` when `ok`, else `null` (the Python `x if cond else None`).
fn rounded_if(ok: bool, digits: usize, value: impl FnOnce() -> f64) -> Value {
    if ok {
        rounded(value(), digits)
    } else {
        Value::Null
    }
}

/// The prompt half of `timings`: `cache_n`, `prompt_n`, `prompt_ms` and the two rates.
fn insert_prompt_timings(out: &mut Map<String, Value>, cache_n: u64, prompt_n: u64, prompt_ms: f64) {
    out.insert("cache_n".into(), cache_n.into());
    out.insert("prompt_n".into(), prompt_n.into());
    out.insert("prompt_ms".into(), rounded(prompt_ms, 1));
    out.insert(
        "prompt_per_token_ms".into(),
        rounded_if(prompt_n > 0, 3, || prompt_ms / prompt_n as f64),
    );
    out.insert(
        "prompt_per_second".into(),
        rounded_if(prompt_n > 0 && prompt_ms > 0.0, 1, || {
            prompt_n as f64 / (prompt_ms / 1000.0)
        }),
    );
}

/// The decode half of `timings`: `predicted_*` over the engine's own count (`decoded`).
fn insert_decode_timings(out: &mut Map<String, Value>, generated: u64, decoded: u64, decode_ms: f64) {
    out.insert("predicted_n".into(), generated.into());
    out.insert("predicted_ms".into(), rounded(decode_ms, 1));
    out.insert(
        "predicted_per_token_ms".into(),
        rounded_if(decoded > 0, 3, || decode_ms / decoded as f64),
    );
    out.insert(
        "predicted_per_second".into(),
        rounded_if(decoded > 0 && decode_ms > 0.0, 1, || {
            decoded as f64 / (decode_ms / 1000.0)
        }),
    );
}

/// `request_timings(prompt_tokens, generated, last)`. `generated` is the client-visible completion
/// token count.
pub fn request_timings(last: &Last, generated: u64) -> Value {
    let cache_n = last.reused.unwrap_or(0);
    let prompt_n = last.prompt_tokens.saturating_sub(cache_n);
    let decoded = if last.generated > 0 {
        last.generated
    } else {
        generated
    };
    let mut out = Map::new();
    insert_prompt_timings(&mut out, cache_n, prompt_n, last.prompt_ms);
    insert_decode_timings(&mut out, generated, decoded, last.decode_ms);
    if let Some(offered) = last.drafts_offered {
        out.insert("draft_n".into(), offered.into());
        out.insert(
            "draft_n_accepted".into(),
            last.drafts_accepted.unwrap_or(0).into(),
        );
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_rounding_is_exact_and_ties_to_even() {
        assert_eq!(py_round(2.675, 2), 2.67); // the binary value is below the tie
        assert_eq!(py_round(0.25, 1), 0.2); // an exact tie goes to even
        assert_eq!(py_round(0.35, 1), 0.3); // 0.35 is below the tie in binary
        assert_eq!(py_round(1234.5678, 1), 1234.6);
        assert_eq!(py_round(0.0, 3), 0.0);
    }

    #[test]
    fn timings_use_llama_cpp_names() {
        let t = request_timings(
            &Last {
                prompt_tokens: 100,
                generated: 50,
                prompt_ms: 250.0,
                decode_ms: 1000.0,
                reused: Some(60),
                drafts_offered: Some(10),
                drafts_accepted: Some(7),
            },
            50,
        );
        assert_eq!(t["cache_n"], 60);
        assert_eq!(t["prompt_n"], 40);
        assert_eq!(t["prompt_per_token_ms"], 6.25);
        assert_eq!(t["prompt_per_second"], 160.0);
        assert_eq!(t["predicted_per_second"], 50.0);
        assert_eq!(t["draft_n"], 10);
        assert_eq!(t["draft_n_accepted"], 7);
        let none = request_timings(&Last::default(), 0);
        assert!(none["prompt_per_token_ms"].is_null());
        assert!(none.get("draft_n").is_none());
    }
}
