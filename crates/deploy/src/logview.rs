//! `leleka logs` and `leleka report`: reading the service's own logs back, and bundling the facts a person needs to attach to feedback.
//!
//! The logs are the files `STATE/logs/{leleka,engine,gateway,api,requests}.log` (+ the rotated generations `.1`..`.N`), written by
//! the processes as one JSON object per line (`leleka-obs`). A line that is not JSON (an engine start-up line, a library message,
//! a line of an older build) is kept as free text of its source. Nothing here writes to the logs, contacts a network or
//! sends anything: `report` produces one local file, and only when asked to with `--yes`.
use crate::cli::UpOptions;
use leleka_obs::{Level, format_utc_ms, now_ms, parse_duration_ms, parse_utc_ms, redact};
use serde_json::{Map, Value, json};
use std::{
    collections::VecDeque,
    io::{BufRead, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

/// The log sources, in the order `leleka logs` lists them.
pub const SOURCES: [&str; 5] = ["leleka", "engine", "gateway", "api", "requests"];
/// Never read more than this from the end of one file for a plain tail (a request search reads the whole file).
const TAIL_SCAN_BYTES: u64 = 8 << 20;
/// A request record is ~0.6 KB: this many bytes of `requests.log` hold several thousand of them.
const RECORDS_SCAN_BYTES: u64 = 6 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub ts_ms: Option<u64>,
    pub level: Level,
    pub comp: String,
    pub ev: String,
    pub fields: Map<String, Value>,
    pub raw: String,
    pub source: String,
}

fn legacy_level(raw: &str) -> Level {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("panicked")
        || lower.contains(" error")
        || lower.starts_with("error")
        || lower.contains("fatal")
    {
        Level::Error
    } else if lower.contains("warning")
        || lower.contains("warn")
        || lower.contains("failed")
        || lower.contains("exited")
        || lower.contains("lost")
    {
        Level::Warn
    } else {
        Level::Info
    }
}

/// One log line. JSON objects with `ts`/`lvl`/`comp`/`ev` are structured; `YYYY-MM-DDTHH:MM:SSZ leleka: text` is the
/// supervisor's older form; anything else is free text of `source`.
pub fn parse_line(raw: &str, source: &str) -> Entry {
    let raw = raw.trim_end_matches(['\r', '\n']);
    if raw.starts_with('{')
        && let Ok(Value::Object(mut object)) = serde_json::from_str::<Value>(raw)
    {
        let take = |object: &mut Map<String, Value>, key: &str| {
            object
                .remove(key)
                .and_then(|v| v.as_str().map(str::to_owned))
        };
        let ts_ms = take(&mut object, "ts").and_then(|t| parse_utc_ms(&t));
        let level = take(&mut object, "lvl")
            .and_then(|l| Level::parse(&l))
            .unwrap_or(Level::Info);
        let comp = take(&mut object, "comp").unwrap_or_else(|| source.to_owned());
        let ev = take(&mut object, "ev").unwrap_or_else(|| "msg".to_owned());
        return Entry {
            ts_ms,
            level,
            comp,
            ev,
            fields: object,
            raw: raw.to_owned(),
            source: source.to_owned(),
        };
    }
    if let Some((stamp, rest)) = raw.split_once(' ')
        && let Some(ts_ms) = parse_utc_ms(stamp)
    {
        let text = rest.strip_prefix("leleka: ").unwrap_or(rest);
        let mut fields = Map::new();
        fields.insert("msg".into(), Value::String(text.to_owned()));
        return Entry {
            ts_ms: Some(ts_ms),
            level: legacy_level(text),
            comp: source.to_owned(),
            ev: "msg".into(),
            fields,
            raw: raw.to_owned(),
            source: source.to_owned(),
        };
    }
    let mut fields = Map::new();
    fields.insert("msg".into(), Value::String(raw.to_owned()));
    Entry {
        ts_ms: None,
        level: legacy_level(raw),
        comp: source.to_owned(),
        ev: "msg".into(),
        fields,
        raw: raw.to_owned(),
        source: source.to_owned(),
    }
}

/// `ts LEVEL comp ev key=value ...` for a person.
pub fn render_entry(entry: &Entry) -> String {
    let stamp = entry
        .ts_ms
        .map_or_else(|| "                        ".to_owned(), format_utc_ms);
    let mut line = format!(
        "{stamp} {:<5} {} {}",
        entry.level.as_str().to_ascii_uppercase(),
        entry.comp,
        entry.ev
    );
    for (key, value) in &entry.fields {
        match value {
            Value::String(text) if key == "msg" => {
                line.push(' ');
                line.push_str(text);
            }
            Value::String(text) if text.contains([' ', '"']) => {
                line.push_str(&format!(" {key}={text:?}"))
            }
            Value::String(text) => line.push_str(&format!(" {key}={text}")),
            other => line.push_str(&format!(" {key}={other}")),
        }
    }
    line
}

/// `NAME.log.3`, `NAME.log.2`, `NAME.log.1`, `NAME.log`: oldest first.
pub fn generations(dir: &Path, name: &str) -> Vec<PathBuf> {
    let mut files: Vec<(u32, PathBuf)> = Vec::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let live = format!("{name}.log");
    for item in read.flatten() {
        let file = item.file_name().to_string_lossy().into_owned();
        if file == live {
            files.push((0, item.path()));
        } else if let Some(n) = file
            .strip_prefix(&format!("{live}."))
            .and_then(|n| n.parse::<u32>().ok())
        {
            files.push((n, item.path()));
        }
    }
    files.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    files.into_iter().map(|(_, path)| path).collect()
}

/// Every source present in `dir` (the known ones first, then any other `*.log`).
pub fn sources_in(dir: &Path) -> Vec<String> {
    let mut found: Vec<String> = SOURCES
        .iter()
        .filter(|s| !generations(dir, s).is_empty())
        .map(|s| (*s).to_owned())
        .collect();
    if let Ok(read) = std::fs::read_dir(dir) {
        for item in read.flatten() {
            let name = item.file_name().to_string_lossy().into_owned();
            if let Some(stem) = name.strip_suffix(".log")
                && !found.iter().any(|f| f == stem)
            {
                found.push(stem.to_owned());
            }
        }
    }
    found
}

/// Call `each` with every line of `path`, from the last `limit` bytes when it is longer (the partial first line is skipped).
pub fn for_each_line(
    path: &Path,
    limit: Option<u64>,
    mut each: impl FnMut(&str),
) -> std::io::Result<()> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut skip_first = false;
    if let Some(limit) = limit
        && len > limit
    {
        file.seek(SeekFrom::Start(len - limit))?;
        skip_first = true;
    }
    let mut reader = std::io::BufReader::with_capacity(1 << 16, file);
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        if reader.read_until(b'\n', &mut buffer)? == 0 {
            break;
        }
        if skip_first {
            skip_first = false;
            continue;
        }
        let text = String::from_utf8_lossy(&buffer);
        let text = text.trim_end_matches(['\r', '\n']);
        if !text.is_empty() {
            each(text);
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Filter {
    pub since_ms: Option<u64>,
    pub min_level: Level,
    pub component: Option<String>,
    pub source: Option<String>,
    /// A request id or a prefix of one (at least 6 characters).
    pub request: Option<String>,
    pub tail: usize,
}

impl Default for Filter {
    fn default() -> Self {
        Filter {
            since_ms: None,
            min_level: Level::Debug,
            component: None,
            source: None,
            request: None,
            tail: 50,
        }
    }
}

impl Filter {
    fn matches(&self, entry: &Entry) -> bool {
        if entry.level < self.min_level {
            return false;
        }
        if self
            .since_ms
            .is_some_and(|since| entry.ts_ms.is_none_or(|ts| ts < since))
        {
            return false;
        }
        if self
            .component
            .as_deref()
            .is_some_and(|c| !entry.comp.eq_ignore_ascii_case(c))
        {
            return false;
        }
        if let Some(id) = &self.request {
            let id = id.to_ascii_lowercase();
            let by_field = entry
                .fields
                .get("rid")
                .and_then(Value::as_str)
                .is_some_and(|rid| rid.to_ascii_lowercase().starts_with(&id));
            if !by_field && !entry.raw.to_ascii_lowercase().contains(&id) {
                return false;
            }
        }
        true
    }
}

/// The entries of the log directory that pass `filter`, oldest first, at most `filter.tail` (the newest ones).
pub fn collect(dir: &Path, filter: &Filter) -> Vec<Entry> {
    let mut all: Vec<Entry> = Vec::new();
    for source in sources_in(dir) {
        if filter.source.as_deref().is_some_and(|s| s != source) {
            continue;
        }
        let mut kept: VecDeque<Entry> = VecDeque::new();
        // a time-less line takes the time of the line before it, so that it sorts next to its neighbours
        let mut last_ts: Option<u64> = None;
        for path in generations(dir, &source) {
            let limit = if filter.request.is_some() {
                None
            } else {
                Some(TAIL_SCAN_BYTES)
            };
            let _ = for_each_line(&path, limit, |line| {
                let mut entry = parse_line(line, &source);
                match entry.ts_ms {
                    Some(ts) => last_ts = Some(ts),
                    None => entry.ts_ms = last_ts,
                }
                if filter.matches(&entry) {
                    if kept.len() == filter.tail.max(1) {
                        kept.pop_front();
                    }
                    kept.push_back(entry);
                }
            });
        }
        all.extend(kept);
    }
    all.sort_by_key(|entry| entry.ts_ms.unwrap_or(0));
    let skip = all.len().saturating_sub(filter.tail.max(1));
    all.split_off(skip)
}

fn merge_fields(base: &mut Map<String, Value>, engine: &Map<String, Value>) {
    for (key, value) in engine {
        if key == "rid" {
            continue;
        }
        // The API's figures (`ptok`, `ctok`, `otok`, `dec_tps`...) and the engine's own differ in how they are measured: keep both.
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

/// The newest `last` joined request records of `dir` (oldest first). Reads the end of `requests.log` and `engine.log` only.
pub fn recent_requests(dir: &Path, last: usize) -> Vec<Value> {
    let mut entries: Vec<Entry> = Vec::new();
    for source in ["requests", "api", "engine"] {
        for path in generations(dir, source) {
            let _ = for_each_line(&path, Some(RECORDS_SCAN_BYTES), |line| {
                if line.contains("\"ev\":\"request\"") {
                    let entry = parse_line(line, source);
                    if entry.ev == "request" {
                        entries.push(entry);
                    }
                }
            });
        }
    }
    entries.sort_by_key(|e| e.ts_ms.unwrap_or(0));
    let mut records = join_requests(&entries);
    let skip = records.len().saturating_sub(last);
    records.split_off(skip)
}

fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    Some(sorted[index.min(sorted.len() - 1)])
}

fn number_list(records: &[Value], key: &str) -> Vec<f64> {
    let mut values: Vec<f64> = records
        .iter()
        .filter_map(|r| r.get(key).and_then(Value::as_f64))
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// Counts, percentiles and the error mix of a set of request records.
pub fn summarize(records: &[Value]) -> Value {
    let mut outcomes: Map<String, Value> = Map::new();
    let mut errors: Map<String, Value> = Map::new();
    let (mut restarts, mut prompt, mut cached) = (0u64, 0u64, 0u64);
    for r in records {
        let bump = |map: &mut Map<String, Value>, key: &str| {
            let n = map.get(key).and_then(Value::as_u64).unwrap_or(0);
            map.insert(key.to_owned(), json!(n + 1));
        };
        bump(
            &mut outcomes,
            r.get("fin").and_then(Value::as_str).unwrap_or("?"),
        );
        if let Some(class) = r
            .get("err")
            .and_then(Value::as_str)
            .filter(|c| *c != "none")
        {
            bump(&mut errors, class);
        }
        restarts += u64::from(r.get("restart").and_then(Value::as_bool).unwrap_or(false));
        prompt += r.get("ptok").and_then(Value::as_u64).unwrap_or(0);
        cached += r.get("ctok").and_then(Value::as_u64).unwrap_or(0);
    }
    let stat = |key: &str| {
        let values = number_list(records, key);
        json!({"n": values.len(), "p50": percentile(&values, 0.5), "p95": percentile(&values, 0.95), "max": values.last()})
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
    let last_ts = records
        .last()
        .and_then(|r| r.get("ts").and_then(Value::as_str))
        .and_then(parse_utc_ms);
    if recent.is_empty() {
        return last_ts.map(|t| {
            format!(
                "requests: none in the last 15 min (the last one {} ago)",
                crate::app::age_text(now.saturating_sub(t) / 1000)
            )
        });
    }
    let s = summarize(&recent);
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
    Some(format!(
        "requests: {} in the last 15 min ({} failed), time to first token p50 {} / p95 {} ms, decode p50 {} tok/s, prefix cache hit {}",
        recent.len(),
        failed,
        p("ttft_ms", "p50").map_or("?".into(), |v| format!("{v:.0}")),
        p("ttft_ms", "p95").map_or("?".into(), |v| format!("{v:.0}")),
        p("decode_tps", "p50").map_or("?".into(), |v| format!("{v:.1}")),
        s["cache_hit_ratio"]
            .as_f64()
            .map_or("?".into(), |v| format!("{:.0}%", v * 100.0)),
    ))
}

// ---------------------------------------------------------------------------------------------------------------
// leleka logs

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogsArgs {
    pub tail: Option<usize>,
    pub since: Option<String>,
    pub level: Option<String>,
    pub component: Option<String>,
    pub source: Option<String>,
    pub request: Option<String>,
    pub follow: bool,
}

/// `--since` is a duration (`15m`, `2h`, `1d`) back from now or a UTC time (`2026-11-02T10:00:00Z`).
pub fn parse_since(text: &str, now: u64) -> Result<u64, String> {
    if let Some(ms) = parse_duration_ms(text) {
        return Ok(now.saturating_sub(ms));
    }
    parse_utc_ms(text).ok_or_else(|| format!("--since {text:?}: use a duration such as 15m, 2h, 1d or a UTC time such as 2026-11-02T10:00:00Z"))
}

pub fn filter_from(args: &LogsArgs, now: u64) -> Result<Filter, String> {
    let mut filter = Filter {
        tail: args.tail.unwrap_or(50),
        ..Filter::default()
    };
    if let Some(since) = &args.since {
        filter.since_ms = Some(parse_since(since, now)?);
        if args.tail.is_none() {
            filter.tail = usize::MAX / 2;
        }
    }
    if let Some(level) = &args.level {
        filter.min_level = Level::parse(level)
            .ok_or_else(|| format!("--level {level:?}: use debug, info, warn or error"))?;
    }
    if let Some(request) = &args.request {
        if request.len() < 6 {
            return Err("--request needs at least 6 characters of the request id".into());
        }
        filter.request = Some(request.clone());
        if args.tail.is_none() {
            filter.tail = 500;
        }
    }
    filter.component = args.component.clone();
    filter.source = args.source.clone();
    Ok(filter)
}

/// What reaches the screen has the credential scrub applied once more: a line written by another program (a library message in
/// `engine.log`) or by an older build was not scrubbed on its way in, and a person may paste this output into a bug report.
fn print_entries(entries: &[Entry], raw: bool) {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for entry in entries {
        let line = if raw {
            entry.raw.clone()
        } else {
            render_entry(entry)
        };
        if writeln!(out, "{}", redact::scrub(&line)).is_err() {
            return; // a closed pipe (`| head`) is not an error
        }
    }
}

pub fn run_logs(opts: &UpOptions, args: &LogsArgs) -> i32 {
    let dir = opts.dirs.paths().logs();
    let now = now_ms();
    let filter = match filter_from(args, now) {
        Ok(filter) => filter,
        Err(message) => {
            eprintln!("leleka: {message}");
            return 2;
        }
    };
    if !dir.is_dir() {
        eprintln!(
            "leleka: no log directory {} (the service has not run with this --state-dir)",
            dir.display()
        );
        return 1;
    }
    let entries = collect(&dir, &filter);
    if args.request.is_some() {
        let joined = join_requests(&entries);
        print_entries(&entries, opts.json);
        match joined.as_slice() {
            [] if entries.is_empty() => {
                eprintln!(
                    "leleka: no line mentions that request id in the retained logs (rotation keeps the newest {} MiB per file)",
                    crate::logs::DEFAULT_LIMIT_BYTES >> 20
                );
                return 1;
            }
            [] => {}
            records => {
                if !opts.json {
                    for record in records {
                        println!(
                            "-- the request as one record (API figures, engine figures prefixed eng_):"
                        );
                        println!(
                            "{}",
                            serde_json::to_string_pretty(record).unwrap_or_default()
                        );
                    }
                }
            }
        }
        return 0;
    }
    print_entries(&entries, opts.json);
    if entries.is_empty() && !args.follow {
        eprintln!("leleka: no matching log lines in {}", dir.display());
    }
    if args.follow {
        return follow(
            &dir,
            &filter,
            opts.json,
            entries.iter().filter_map(|e| e.ts_ms).max().unwrap_or(now),
        );
    }
    0
}

/// `--follow`: poll the live files once a second and print what was appended (until interrupted).
fn follow(dir: &Path, filter: &Filter, raw: bool, mut after_ms: u64) -> i32 {
    let mut offsets: std::collections::HashMap<PathBuf, u64> = std::collections::HashMap::new();
    for source in sources_in(dir) {
        if let Some(path) = generations(dir, &source).pop() {
            offsets.insert(
                path.clone(),
                std::fs::metadata(&path).map_or(0, |m| m.len()),
            );
        }
    }
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let mut fresh: Vec<Entry> = Vec::new();
        for source in sources_in(dir) {
            if filter.source.as_deref().is_some_and(|s| s != source) {
                continue;
            }
            let Some(path) = generations(dir, &source).pop() else {
                continue;
            };
            let len = std::fs::metadata(&path).map_or(0, |m| m.len());
            let offset = offsets.entry(path.clone()).or_insert(0);
            if len < *offset {
                *offset = 0; // rotated (copy-truncated): start again
            }
            if len == *offset {
                continue;
            }
            if let Ok(mut file) = std::fs::File::open(&path)
                && file.seek(SeekFrom::Start(*offset)).is_ok()
            {
                let mut text = String::new();
                let mut limited = (&mut file).take(len - *offset);
                if limited.read_to_string(&mut text).is_ok() {
                    // only whole lines; a partial last line is read again next time
                    let whole = text.rfind('\n').map_or(0, |i| i + 1);
                    *offset += whole as u64;
                    for line in text[..whole].lines().filter(|l| !l.is_empty()) {
                        let entry = parse_line(line, &source);
                        if filter.matches(&Entry {
                            ts_ms: entry.ts_ms.or(Some(after_ms)),
                            ..entry.clone()
                        }) {
                            fresh.push(entry);
                        }
                    }
                }
            }
        }
        fresh.sort_by_key(|e| e.ts_ms.unwrap_or(0));
        if let Some(ts) = fresh.iter().filter_map(|e| e.ts_ms).max() {
            after_ms = after_ms.max(ts);
        }
        print_entries(&fresh, raw);
        let _ = std::io::stdout().flush();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// leleka report

#[derive(Clone, Debug, PartialEq)]
pub struct ReportArgs {
    /// Where to write; `-` for standard output. Default: `STATE/reports/leleka-report-<UTC>.json`.
    pub out: Option<String>,
    /// Request records to include.
    pub last: usize,
    /// The explicit opt-in. Without it `report` only shows what it would contain.
    pub yes: bool,
}

impl Default for ReportArgs {
    fn default() -> Self {
        ReportArgs {
            out: None,
            last: 50,
            yes: false,
        }
    }
}

/// Make a value fit to leave the machine: user text and credential keys become `[redacted]`, credentials and token-shaped runs
/// are scrubbed from every string, and the home directory becomes `~`.
pub fn sanitize(value: &mut Value, home: Option<&str>) {
    match value {
        Value::String(text) => {
            let mut clean = redact::scrub(text).into_owned();
            if let Some(home) = home.filter(|h| h.len() > 1) {
                clean = clean.replace(home, "~");
                if home.contains('\\') {
                    clean = clean.replace(&home.replace('\\', "/"), "~");
                }
            }
            *text = clean;
        }
        Value::Array(items) => items.iter_mut().for_each(|v| sanitize(v, home)),
        Value::Object(map) => {
            for (key, v) in map.iter_mut() {
                if v.is_string() && redact::classify_key(key) != redact::KeyClass::Plain {
                    *v = Value::String(redact::MARK.to_owned());
                } else {
                    sanitize(v, home);
                }
            }
        }
        _ => {}
    }
}

/// Everything that makes a report, gathered without contacting any network service.
pub struct ReportInputs {
    pub now_ms: u64,
    pub version: String,
    pub config: Option<Value>,
    pub expert_tier: Option<Value>,
    pub host: Value,
    pub service: Option<Value>,
    pub recent: Vec<Value>,
    pub warnings: Vec<Entry>,
    pub log_files: Vec<(String, u64)>,
}

pub fn build_report(inputs: &ReportInputs, home: Option<&str>) -> Value {
    let warnings: Vec<Value> = inputs
        .warnings
        .iter()
        .map(|e| {
            let mut v = json!({"ts": e.ts_ms.map(format_utc_ms), "lvl": e.level.as_str(), "comp": e.comp, "ev": e.ev});
            let text = e.fields.get("msg").and_then(Value::as_str).map(str::to_owned).unwrap_or_else(|| {
                // a structured event: its scalar fields, no free text beyond the engine's own reason strings
                e.fields.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
            });
            v["text"] = Value::String(redact::clip(&text, 300).to_owned());
            v
        })
        .collect();
    let mut report = json!({
        "report_version": 1,
        "created_utc": format_utc_ms(inputs.now_ms),
        "about": "Written locally by `leleka report`. It holds versions, settings, hardware, service health, request statistics and recent warnings. It holds no prompts, no model output, no API key or token. Nothing was sent anywhere; you decide whether to attach it.",
        "build": inputs.version.lines().map(str::to_owned).collect::<Vec<_>>(),
        "install": inputs.config,
        "expert_tier": inputs.expert_tier,
        "host": inputs.host,
        "service": inputs.service,
        "requests": {
            "summary": summarize(&inputs.recent),
            "last": inputs.recent,
        },
        "warnings": warnings,
        "log_files": inputs.log_files.iter().map(|(name, bytes)| json!({"file": name, "bytes": bytes})).collect::<Vec<_>>(),
    });
    sanitize(&mut report, home);
    report
}

fn host_facts() -> Value {
    let facts = crate::facts::probe(&crate::facts::ProbeRequest::default());
    json!({
        "os": facts.os,
        "arch": facts.arch,
        "wsl": facts.wsl,
        "cpu_cores": facts.cpu_cores,
        "ram_total_mib": facts.memory.total >> 20,
        "ram_available_mib": facts.memory.available >> 20,
        "swap_total_mib": facts.memory.swap_total >> 20,
        "gpus": facts.gpus.iter().map(|g| json!({"name": g.name, "driver": g.driver, "vram_total_mib": g.vram_total_mib, "sm": g.sm})).collect::<Vec<_>>(),
    })
}

/// The settings that explain behaviour, from the run configuration (no paths of the model volume, no ports, no tokens).
fn install_summary(config: &crate::config::RunConfig) -> Value {
    json!({
        "leleka_version": config.leleka_version,
        "model_id": config.model_id,
        "model_digest": config.model_digest,
        "profile": config.profile.name,
        "preset": config.preset,
        "kar_source": config.profile.kar_source.as_str(),
        "gpu": config.gpu,
        "expert_tier_enabled": config.expert_tier,
        "logs": {"limit_mib": config.logs.limit_mib, "keep": config.logs.keep},
        "engine_env_keys": config.engine_env.keys().collect::<Vec<_>>(),
    })
}

fn service_summary(status: &Value, now_secs: u64) -> Value {
    json!({
        "phase": status["phase"],
        "ready": status["ready"],
        "uptime_s": status["started_unix"].as_u64().map(|s| now_secs.saturating_sub(s)),
        "engine_restarts_total": status["restarts_total"],
        "last_restart_unix": status["last_restart_unix"],
        "last_restart_reason": status["last_restart_reason"],
        "health": status["health"],
        "log_bytes": status["log_bytes"],
        "message": status["message"],
    })
}

/// Register what must never appear in the report: the API key and the internal tokens.
fn register_local_secrets(paths: &crate::layout::Paths) {
    if let Ok(key) = std::fs::read_to_string(paths.api_key()) {
        redact::register_secret(key.trim());
    }
    if let Ok(text) = std::fs::read_to_string(paths.env_file()) {
        for (_, value) in crate::facts::parse_env_file(&text) {
            redact::register_secret(&value);
        }
    }
}

pub fn gather_report(opts: &UpOptions, last: usize) -> (ReportInputs, Option<String>) {
    let paths = opts.dirs.paths();
    register_local_secrets(&paths);
    let now = now_ms();
    let config = crate::config::RunConfig::read(&paths.run_config()).ok();
    let expert_tier = config.as_ref().map(|c| {
        serde_json::to_value(crate::expert_profile::tier_report(c, &c.dirs().assets))
            .unwrap_or(Value::Null)
    });
    let service = std::fs::read_to_string(paths.status_file())
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .map(|s| service_summary(&s, now / 1000));
    let logs_dir = paths.logs();
    let warnings = collect(
        &logs_dir,
        &Filter {
            min_level: Level::Warn,
            tail: 50,
            ..Filter::default()
        },
    );
    let mut log_files = Vec::new();
    if let Ok(read) = std::fs::read_dir(&logs_dir) {
        for item in read.flatten() {
            if let Ok(meta) = item.metadata()
                && meta.is_file()
            {
                log_files.push((item.file_name().to_string_lossy().into_owned(), meta.len()));
            }
        }
    }
    log_files.sort();
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok();
    (
        ReportInputs {
            now_ms: now,
            version: crate::app::version_text(),
            config: config.as_ref().map(install_summary),
            expert_tier,
            host: host_facts(),
            service,
            recent: recent_requests(&logs_dir, last),
            warnings,
            log_files,
        },
        home,
    )
}

pub fn run_report(opts: &UpOptions, args: &ReportArgs) -> i32 {
    let paths = opts.dirs.paths();
    let (inputs, home) = gather_report(opts, args.last);
    let report = build_report(&inputs, home.as_deref());
    let text = serde_json::to_string_pretty(&report).unwrap_or_default() + "\n";
    let stamp = format_utc_ms(inputs.now_ms)
        .replace([':', '.'], "")
        .replace("T", "-")
        .replace('Z', "");
    let destination = match args.out.as_deref() {
        Some("-") => None,
        Some(path) => Some(PathBuf::from(path)),
        None => Some(
            paths
                .dirs
                .state
                .join("reports")
                .join(format!("leleka-report-{stamp}.json")),
        ),
    };
    if !args.yes {
        println!("leleka report: nothing has been written or sent. A report would contain:");
        println!(
            "  build         {} lines (version, commit, Strata pin, target)",
            inputs.version.lines().count()
        );
        println!(
            "  install       profile, preset, model digest, expert tier ON/OFF with the table's digest"
        );
        println!("  host          OS, CPU cores, RAM, GPU names and VRAM");
        println!(
            "  service       phase, uptime, engine restarts and the last restart's reason, health"
        );
        println!(
            "  requests      statistics and the last {} request records ({} found): ids, token counts, timings, outcome",
            args.last,
            inputs.recent.len()
        );
        println!(
            "  warnings      {} recent warning and error lines of the logs (secrets removed, text clipped)",
            inputs.warnings.len()
        );
        println!(
            "  never         prompts, model output, tool arguments, the API key, tokens, host name"
        );
        println!("  size          {} bytes", text.len());
        match &destination {
            Some(path) => println!("  would write   {}", path.display()),
            None => println!("  would write   standard output"),
        }
        println!(
            "The file stays on this machine; you attach it to your feedback yourself. Nothing is ever uploaded by Leleka."
        );
        println!(
            "Run `leleka report --yes` to write it (add --out FILE to choose where, --last N for more request records)."
        );
        return 3;
    }
    match destination {
        None => {
            print!("{text}");
            0
        }
        Some(path) => match write_report(&path, &text) {
            Ok(()) => {
                println!(
                    "leleka report: wrote {} ({} bytes). Attach that file to your feedback; review it first if you like, it is plain JSON.",
                    path.display(),
                    text.len()
                );
                0
            }
            Err(error) => {
                eprintln!("leleka: cannot write {}: {error}", path.display());
                1
            }
        },
    }
}

fn write_report(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("json.tmp");
    {
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&temp)?
        };
        #[cfg(not(unix))]
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp)?;
        file.write_all(text.as_bytes())?;
        file.flush()?;
    }
    std::fs::rename(&temp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn api_line(rid: &str, ts: &str, fin: &str, ttft: u64, tps: f64) -> String {
        format!(
            "{{\"ts\":\"{ts}\",\"lvl\":\"info\",\"comp\":\"api\",\"ev\":\"request\",\"rid\":\"{rid}\",\"sid\":\"s-1\",\"ep\":\"responses\",\"fin\":\"{fin}\",\"ptok\":1000,\"ctok\":900,\"otok\":50,\"ttft_ms\":{ttft},\"dec_tps\":{tps},\"ms\":5000,\"restart\":false,\"err\":\"none\"}}"
        )
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("leleka-logview-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn json_lines_old_supervisor_lines_and_free_text_all_parse() {
        let e = parse_line(
            &api_line("req-1", "2026-11-02T10:00:00.250Z", "stop", 800, 70.5),
            "requests",
        );
        assert_eq!(
            (e.comp.as_str(), e.ev.as_str(), e.level),
            ("api", "request", Level::Info)
        );
        assert_eq!(e.fields["rid"], "req-1");
        assert!(e.ts_ms.is_some() && !e.fields.contains_key("ts"));
        let old = parse_line(
            "2026-11-02T10:00:00Z leleka: engine exited (signal 9); the API reports not-ready",
            "leleka",
        );
        assert_eq!((old.level, old.ts_ms.is_some()), (Level::Warn, true));
        assert_eq!(
            old.fields["msg"],
            "engine exited (signal 9); the API reports not-ready"
        );
        let text = parse_line("loading 4096 experts", "engine");
        assert_eq!(
            (text.ts_ms, text.comp.as_str(), text.level),
            (None, "engine", Level::Info)
        );
        assert_eq!(
            parse_line("thread 'main' panicked at x.rs:1", "engine").level,
            Level::Error
        );
    }

    #[test]
    fn rotated_generations_are_read_oldest_first_and_filters_apply() {
        let dir = scratch("gens");
        let name = |s: &str| dir.join(s);
        std::fs::write(
            name("api.log.2"),
            format!(
                "{}\n",
                api_line("req-a", "2026-11-02T09:00:00.000Z", "stop", 1, 1.0)
            ),
        )
        .unwrap();
        std::fs::write(
            name("api.log.1"),
            format!(
                "{}\n",
                api_line("req-b", "2026-11-02T09:30:00.000Z", "length", 2, 2.0)
            ),
        )
        .unwrap();
        std::fs::write(
            name("api.log"),
            format!(
                "{}\n{{\"ts\":\"2026-11-02T10:05:00.000Z\",\"lvl\":\"warn\",\"comp\":\"api\",\"ev\":\"engine_lost\",\"reason\":\"gone\"}}\nnot json at all\n",
                api_line("req-c", "2026-11-02T10:00:00.000Z", "error", 3, 3.0)
            ),
        )
        .unwrap();
        let all = collect(
            &dir,
            &Filter {
                tail: 100,
                ..Filter::default()
            },
        );
        let ids: Vec<_> = all
            .iter()
            .filter_map(|e| e.fields.get("rid").and_then(Value::as_str))
            .collect();
        assert_eq!(ids, ["req-a", "req-b", "req-c"]);
        assert_eq!(
            all.len(),
            5,
            "the free-text line is kept, next to its neighbours in time"
        );
        let warn = collect(
            &dir,
            &Filter {
                min_level: Level::Warn,
                tail: 100,
                ..Filter::default()
            },
        );
        assert!(
            warn.iter().all(|e| e.level >= Level::Warn)
                && warn.iter().any(|e| e.ev == "engine_lost")
        );
        let since = parse_utc_ms("2026-11-02T09:45:00Z").unwrap();
        let recent = collect(
            &dir,
            &Filter {
                since_ms: Some(since),
                tail: 100,
                ..Filter::default()
            },
        );
        assert!(
            recent.iter().all(|e| e.ts_ms.unwrap() >= since) && recent.len() == 3,
            "{recent:?}"
        );
        let tail = collect(
            &dir,
            &Filter {
                tail: 2,
                ..Filter::default()
            },
        );
        assert_eq!(tail.len(), 2);
        let by_id = collect(
            &dir,
            &Filter {
                request: Some("REQ-b".into()),
                tail: 100,
                ..Filter::default()
            },
        );
        assert_eq!(by_id.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_api_record_and_the_engine_line_of_a_request_join_by_id() {
        let engine = "{\"ts\":\"2026-11-02T10:00:00.100Z\",\"lvl\":\"info\",\"comp\":\"engine\",\"ev\":\"request\",\"rid\":\"req-1\",\"rounds\":10,\"tok_per_round\":3.2,\"tier_vram_pct\":91.5}";
        let entries = vec![
            parse_line(
                &api_line("req-1", "2026-11-02T10:00:01.000Z", "stop", 800, 70.0),
                "requests",
            ),
            parse_line(engine, "engine"),
            parse_line(
                &api_line("req-2", "2026-11-02T10:00:02.000Z", "stop", 900, 71.0),
                "requests",
            ),
        ];
        let joined = join_requests(&entries);
        assert_eq!(joined.len(), 2);
        assert_eq!(joined[0]["eng_rounds"], 10);
        assert_eq!(joined[0]["eng_tok_per_round"], 3.2);
        assert!(joined[1].get("eng_rounds").is_none());
        assert_eq!(joined[0]["ts"], "2026-11-02T10:00:01.000Z");
    }

    #[test]
    fn the_summary_has_percentiles_outcomes_and_the_cache_ratio() {
        let records: Vec<Value> = (1..=10)
            .map(|i| json!({"fin": if i == 10 { "error" } else { "stop" }, "err": if i == 10 { "stall" } else { "none" }, "ptok": 1000, "ctok": 900, "ttft_ms": i * 100, "dec_tps": 60.0, "restart": i == 10}))
            .collect();
        let s = summarize(&records);
        assert_eq!(s["count"], 10);
        assert_eq!(s["outcomes"]["stop"], 9);
        assert_eq!(s["errors"]["stall"], 1);
        assert_eq!(s["during_engine_restart"], 1);
        assert_eq!(s["cache_hit_ratio"], 0.9);
        assert_eq!(s["ttft_ms"]["p50"], 600.0);
        assert_eq!(s["ttft_ms"]["max"], 1000.0);
        assert_eq!(summarize(&[])["count"], 0);
    }

    #[test]
    fn the_display_scrubs_a_credential_that_an_older_writer_left_in_a_line() {
        leleka_obs::register_secret("tok-display-secret-0123456789abcdef");
        let entry = parse_line(
            "{\"ts\":\"2026-11-02T10:00:00.000Z\",\"lvl\":\"warn\",\"comp\":\"engine\",\"ev\":\"msg\",\"msg\":\"reply said tok-display-secret-0123456789abcdef\"}",
            "engine",
        );
        let shown = redact::scrub(&render_entry(&entry)).into_owned();
        assert!(!shown.contains("tok-display-secret"), "{shown}");
        assert!(shown.contains("WARN") && shown.contains("engine"));
    }

    #[test]
    fn since_takes_durations_and_times() {
        let now = parse_utc_ms("2026-11-02T12:00:00Z").unwrap();
        assert_eq!(
            parse_since("30m", now).unwrap(),
            parse_utc_ms("2026-11-02T11:30:00Z").unwrap()
        );
        assert_eq!(
            parse_since("2026-11-02T08:00:00Z", now).unwrap(),
            parse_utc_ms("2026-11-02T08:00:00Z").unwrap()
        );
        assert!(parse_since("yesterday", now).is_err());
        assert!(
            filter_from(
                &LogsArgs {
                    request: Some("abc".into()),
                    ..Default::default()
                },
                now
            )
            .is_err()
        );
        assert!(
            filter_from(
                &LogsArgs {
                    level: Some("loud".into()),
                    ..Default::default()
                },
                now
            )
            .is_err()
        );
    }

    fn inputs_with_secrets() -> ReportInputs {
        let leaked_warning = parse_line(
            "{\"ts\":\"2026-11-02T10:05:00.000Z\",\"lvl\":\"warn\",\"comp\":\"api\",\"ev\":\"msg\",\"msg\":\"upstream said Authorization: Bearer abcdef0123456789abcdef0123456789 and the key sk-report-secret-key-0123456789\"}",
            "api",
        );
        ReportInputs {
            now_ms: parse_utc_ms("2026-11-02T10:10:00Z").unwrap(),
            version: "leleka 0.1.0\ncommit       abc (clean)".into(),
            config: Some(
                json!({"profile": "workstation", "assets_hint": "/home/para/work/leleka/models", "prompt": "my private prompt text", "api_key": "sk-report-secret-key-0123456789"}),
            ),
            expert_tier: Some(json!({"on": true, "sha256": "8f59b4aa", "reason": ""})),
            host: json!({"os": "linux", "gpus": [{"name": "NVIDIA GeForce RTX 5090"}]}),
            service: Some(json!({"phase": "ready", "engine_restarts_total": 2})),
            recent: vec![
                json!({"rid": "req-1", "fin": "stop", "ptok": 10, "ttft_ms": 5, "content": "model said hello", "note": "see /home/para/x"}),
            ],
            warnings: vec![leaked_warning],
            log_files: vec![("api.log".into(), 123)],
        }
    }

    #[test]
    fn the_report_holds_no_secret_no_text_and_no_home_directory() {
        redact::register_secret("sk-report-secret-key-0123456789");
        let report = build_report(&inputs_with_secrets(), Some("/home/para"));
        let text = serde_json::to_string_pretty(&report).unwrap();
        for leaked in [
            "sk-report-secret",
            "abcdef0123456789",
            "private prompt",
            "model said hello",
            "/home/para",
        ] {
            assert!(
                !text.contains(leaked),
                "{leaked} leaked into the report:\n{text}"
            );
        }
        for kept in [
            "workstation",
            "RTX 5090",
            "\"engine_restarts_total\": 2",
            "req-1",
            "8f59b4aa",
            "~/x",
        ] {
            assert!(text.contains(kept), "{kept} missing:\n{text}");
        }
        assert_eq!(report["report_version"], 1);
        assert!(text.len() < 8 * 1024, "{} bytes", text.len());
    }

    #[test]
    fn the_report_is_written_only_with_the_opt_in_and_never_over_a_network() {
        let dir = scratch("report");
        let state = dir.join("state");
        std::fs::create_dir_all(state.join("logs")).unwrap();
        std::fs::write(
            state.join("logs").join("requests.log"),
            format!(
                "{}\n",
                api_line("req-9", "2026-11-02T10:00:00.000Z", "stop", 800, 70.0)
            ),
        )
        .unwrap();
        let dirs = crate::layout::Dirs {
            prefix: dir.join("prefix"),
            state: state.clone(),
            assets: dir.join("assets"),
        };
        let opts = crate::cli::tests_options(dirs);
        let out = dir.join("out.json");
        let without_opt_in = ReportArgs {
            out: Some(out.display().to_string()),
            last: 10,
            yes: false,
        };
        assert_eq!(run_report(&opts, &without_opt_in), 3);
        assert!(!out.exists(), "no file without --yes");
        let with_opt_in = ReportArgs {
            yes: true,
            ..without_opt_in
        };
        assert_eq!(run_report(&opts, &with_opt_in), 0);
        let written: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(written["requests"]["last"][0]["rid"], "req-9");
        assert_eq!(written["requests"]["summary"]["count"], 1);
        assert!(!dir.join("out.json.tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_status_line_summarises_the_last_quarter_hour() {
        let dir = scratch("statusline");
        let now = now_ms();
        let line = |i: u64, fin: &str| {
            api_line(
                &format!("req-{i}"),
                &format_utc_ms(now - 60_000 + i),
                fin,
                1000 + i,
                80.0,
            )
        };
        std::fs::write(
            dir.join("requests.log"),
            format!(
                "{}\n{}\n{}\n",
                line(1, "stop"),
                line(2, "error"),
                line(3, "stop")
            ),
        )
        .unwrap();
        let text = recent_requests_line(&dir, now).unwrap();
        assert!(
            text.contains("3 in the last 15 min (1 failed)")
                && text.contains("decode p50 80.0 tok/s")
                && text.contains("cache hit 90%"),
            "{text}"
        );
        assert_eq!(recent_requests_line(&scratch("empty"), now), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
