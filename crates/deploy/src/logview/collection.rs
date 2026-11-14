//! Collecting, joining and summarizing the log entries and request records.

use super::{
    Entry, Filter, Map, Path, RECORDS_SCAN_BYTES, TAIL_SCAN_BYTES, Value, VecDeque, for_each_line, format_utc_ms,
    generations, json, parse_duration_ms, parse_line, parse_utc_ms, sources_in,
};

/// The entries of the log directory that pass `filter`, oldest first, at most `filter.tail` (the newest ones).
pub fn collect(dir: &Path, filter: &Filter) -> Vec<Entry> {
    let mut all: Vec<Entry> = Vec::new();
    for source in sources_in(dir) {
        if filter.source.as_deref().is_some_and(|s| s != source) {
            continue;
        }
        all.extend(kept_entries(dir, filter, &source));
    }
    all.sort_by_key(|entry| entry.ts_ms.unwrap_or(0));
    let skip = all.len().saturating_sub(filter.tail.max(1));
    all.split_off(skip)
}

/// The newest `filter.tail` entries of one source that pass the filter, over all its generations, oldest first.
fn kept_entries(dir: &Path, filter: &Filter, source: &str) -> VecDeque<Entry> {
    let mut kept: VecDeque<Entry> = VecDeque::new();
    // a time-less line takes the time of the line before it, so that it sorts next to its neighbours
    let mut last_ts: Option<u64> = None;
    for path in generations(dir, source) {
        let limit = if filter.request.is_some() {
            None
        } else {
            Some(TAIL_SCAN_BYTES)
        };
        let _ = for_each_line(&path, limit, |line| {
            let mut entry = parse_line(line, source);
            match entry.ts_ms {
                Some(ts) => last_ts = Some(ts),
                None => entry.ts_ms = last_ts,
            }
            if filter.matches(&entry) {
                keep_newest(&mut kept, entry, filter.tail);
            }
        });
    }
    kept
}

fn keep_newest(kept: &mut VecDeque<Entry>, entry: Entry, tail: usize) {
    if kept.len() == tail.max(1) {
        kept.pop_front();
    }
    kept.push_back(entry);
}

pub(super) fn merge_fields(base: &mut Map<String, Value>, engine: &Map<String, Value>) {
    for (key, value) in engine {
        if key == "rid" {
            continue;
        }
        // The API's figures (`ptok`, `ctok`, `otok`, `dec_tps`...) and the engine's own differ in how they are
        // measured: keep both.
        base.insert(format!("eng_{key}"), value.clone());
    }
}

/// The API record of a request joined with the engine's own line of the same request (matched by id): one object.
pub fn join_requests(entries: &[Entry]) -> Vec<Value> {
    let mut joined: Vec<(String, Map<String, Value>)> = Vec::new();
    for entry in entries
        .iter()
        .filter(|e| e.comp == "api" && e.ev == "request")
    {
        if let Some(rid) = entry.fields.get("rid").and_then(Value::as_str) {
            let mut object = entry.fields.clone();
            if let Some(ts) = entry.ts_ms {
                object.insert("ts".into(), Value::String(format_utc_ms(ts)));
            }
            joined.push((rid.to_owned(), object));
        }
    }
    for entry in entries
        .iter()
        .filter(|e| e.comp == "engine" && e.ev == "request")
    {
        if let Some(rid) = entry.fields.get("rid").and_then(Value::as_str)
            && let Some((_, object)) = joined.iter_mut().find(|(id, _)| id == rid)
        {
            merge_fields(object, &entry.fields);
        }
    }
    joined
        .into_iter()
        .map(|(_, object)| Value::Object(object))
        .collect()
}

/// The newest `last` joined request records of `dir` (oldest first). Reads the end of `requests.log` and `engine.log`
/// only.
pub fn recent_requests(dir: &Path, last: usize) -> Vec<Value> {
    let mut entries: Vec<Entry> = Vec::new();
    for source in ["requests", "api", "engine"] {
        for path in generations(dir, source) {
            let _ = for_each_line(&path, Some(RECORDS_SCAN_BYTES), |line| {
                push_request_entry(&mut entries, line, source);
            });
        }
    }
    entries.sort_by_key(|e| e.ts_ms.unwrap_or(0));
    let mut records = join_requests(&entries);
    let skip = records.len().saturating_sub(last);
    records.split_off(skip)
}

fn push_request_entry(entries: &mut Vec<Entry>, line: &str, source: &str) {
    if line.contains("\"ev\":\"request\"") {
        let entry = parse_line(line, source);
        if entry.ev == "request" {
            entries.push(entry);
        }
    }
}

pub(super) fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    Some(sorted[index.min(sorted.len() - 1)])
}

pub(super) fn number_list(records: &[Value], key: &str) -> Vec<f64> {
    let mut values: Vec<f64> = records
        .iter()
        .filter_map(|r| r.get(key).and_then(Value::as_f64))
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// What `summarize` counts over the request records.
struct Tally {
    outcomes: Map<String, Value>,
    errors: Map<String, Value>,
    restarts: u64,
    prompt: u64,
    cached: u64,
}

fn bump(map: &mut Map<String, Value>, key: &str) {
    let n = map.get(key).and_then(Value::as_u64).unwrap_or(0);
    map.insert(key.to_owned(), json!(n + 1));
}

fn tally(records: &[Value]) -> Tally {
    let mut tally = Tally {
        outcomes: Map::new(),
        errors: Map::new(),
        restarts: 0,
        prompt: 0,
        cached: 0,
    };
    for r in records {
        bump(
            &mut tally.outcomes,
            r.get("fin").and_then(Value::as_str).unwrap_or("?"),
        );
        if let Some(class) = r
            .get("err")
            .and_then(Value::as_str)
            .filter(|c| *c != "none")
        {
            bump(&mut tally.errors, class);
        }
        tally.restarts += u64::from(r.get("restart").and_then(Value::as_bool).unwrap_or(false));
        tally.prompt += r.get("ptok").and_then(Value::as_u64).unwrap_or(0);
        tally.cached += r.get("ctok").and_then(Value::as_u64).unwrap_or(0);
    }
    tally
}

/// Counts, percentiles and the error mix of a set of request records.
pub fn summarize(records: &[Value]) -> Value {
    let Tally {
        outcomes,
        errors,
        restarts,
        prompt,
        cached,
    } = tally(records);
    let stat = |key: &str| {
        let values = number_list(records, key);
        json!({
            "n": values.len(), "p50": percentile(&values, 0.5), "p95": percentile(&values, 0.95),
            "max": values.last()
        })
    };
    json!({
        "count": records.len(),
        "outcomes": outcomes,
        "errors": errors,
        "during_engine_restart": restarts,
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "cache_hit_ratio": (prompt > 0).then(|| (cached as f64 / prompt as f64 * 1000.0).round() / 1000.0),
        "queue_ms": stat("q_ms"),
        "ttft_ms": stat("ttft_ms"),
        "decode_tps": stat("dec_tps"),
        "prefill_tps": stat("pf_tps"),
        "total_ms": stat("ms"),
    })
}

/// One line for `leleka status`: the requests of the last quarter hour.
pub fn recent_requests_line(dir: &Path, now: u64) -> Option<String> {
    let records = recent_requests(dir, 2000);
    let cutoff = now.saturating_sub(15 * 60 * 1000);
    let recent: Vec<Value> = records
        .iter()
        .filter(|r| {
            r.get("ts")
                .and_then(Value::as_str)
                .and_then(parse_utc_ms)
                .is_some_and(|t| t >= cutoff)
        })
        .cloned()
        .collect();
    if recent.is_empty() {
        let last_ts = records
            .last()
            .and_then(|r| r.get("ts").and_then(Value::as_str))
            .and_then(parse_utc_ms);
        return last_ts.map(|t| {
            format!(
                "requests: none in the last 15 min (the last one {} ago)",
                crate::app::age_text(now.saturating_sub(t) / 1000)
            )
        });
    }
    Some(describe_recent(&recent))
}

/// The line about the requests of the last quarter hour: how many failed, the latencies, the cache hits.
fn describe_recent(recent: &[Value]) -> String {
    let s = summarize(recent);
    let failed = recent
        .iter()
        .filter(|r| {
            matches!(
                r.get("fin").and_then(Value::as_str),
                Some("error" | "rejected")
            )
        })
        .count();
    let p = |group: &str, which: &str| s[group][which].as_f64();
    format!(
        "requests: {} in the last 15 min ({} failed), time to first token p50 {} / p95 {} ms, decode p50 {} tok/s, \
        prefix cache hit {}",
        recent.len(),
        failed,
        p("ttft_ms", "p50").map_or("?".into(), |v| format!("{v:.0}")),
        p("ttft_ms", "p95").map_or("?".into(), |v| format!("{v:.0}")),
        p("decode_tps", "p50").map_or("?".into(), |v| format!("{v:.1}")),
        s["cache_hit_ratio"]
            .as_f64()
            .map_or("?".into(), |v| format!("{:.0}%", v * 100.0)),
    )
}

/// `--since` is a duration (`15m`, `2h`, `1d`) back from now or a UTC time (`2026-11-02T10:00:00Z`).
pub fn parse_since(text: &str, now: u64) -> Result<u64, String> {
    if let Some(ms) = parse_duration_ms(text) {
        return Ok(now.saturating_sub(ms));
    }
    parse_utc_ms(text).ok_or_else(|| {
        format!(
            "--since {text:?}: use a duration such as 15m, 2h, 1d or a UTC time such \
        as 2026-11-02T10:00:00Z"
        )
    })
}
