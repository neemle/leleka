//! `leleka logs`: the filter, the printing, following and the redaction of a report.

use super::{
    Entry, Filter, Level, LogsArgs, Path, PathBuf, Read, ReportArgs, ReportInputs, Seek, SeekFrom, UpOptions, Value,
    Write, collect, format_utc_ms, generations, join_requests, json, now_ms, parse_line, parse_since, redact,
    render_entry, sources_in, summarize,
};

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

/// What reaches the screen has the credential scrub applied once more: a line written by another program (a library
/// message in `engine.log`) or by an older build was not scrubbed on its way in, and a person may paste this output
/// into a bug report.
pub(super) fn print_entries(entries: &[Entry], raw: bool) {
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
    let now = now_ms();
    let (dir, filter) = match log_directory_and_filter(opts, args, now) {
        Ok(found) => found,
        Err(code) => return code,
    };
    let entries = collect(&dir, &filter);
    if args.request.is_some() {
        return show_request(&entries, opts.json);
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

/// The log directory (it must exist) and the filter of the flags, or the exit code of the refusal.
fn log_directory_and_filter(
    opts: &UpOptions,
    args: &LogsArgs,
    now: u64,
) -> Result<(PathBuf, Filter), i32> {
    let dir = opts.dirs.paths().logs();
    let filter = filter_from(args, now).map_err(|message| {
        eprintln!("leleka: {message}");
        2
    })?;
    if !dir.is_dir() {
        eprintln!(
            "leleka: no log directory {} (the service has not run with this --state-dir)",
            dir.display()
        );
        return Err(1);
    }
    Ok((dir, filter))
}

/// The lines that mention a request, and the request as one record (the API and the engine figures joined).
fn show_request(entries: &[Entry], json: bool) -> i32 {
    let joined = join_requests(entries);
    print_entries(entries, json);
    match joined.as_slice() {
        [] if entries.is_empty() => {
            eprintln!(
                concat!(
                    "leleka: no line mentions that request id in the retained logs ",
                    "(rotation keeps the newest {} MiB per file)"
                ),
                crate::logs::DEFAULT_LIMIT_BYTES >> 20
            );
            return 1;
        }
        [] => {}
        records => {
            if !json {
                print_joined_records(records);
            }
        }
    }
    0
}

fn print_joined_records(records: &[Value]) {
    for record in records {
        println!("-- the request as one record (API figures, engine figures prefixed eng_):");
        println!(
            "{}",
            serde_json::to_string_pretty(record).unwrap_or_default()
        );
    }
}

/// `--follow`: poll the live files once a second and print what was appended (until interrupted).
pub(super) fn follow(dir: &Path, filter: &Filter, raw: bool, mut after_ms: u64) -> i32 {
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
        let mut fresh = appended_entries(dir, filter, &mut offsets, after_ms);
        fresh.sort_by_key(|e| e.ts_ms.unwrap_or(0));
        if let Some(ts) = fresh.iter().filter_map(|e| e.ts_ms).max() {
            after_ms = after_ms.max(ts);
        }
        print_entries(&fresh, raw);
        let _ = std::io::stdout().flush();
    }
}

/// The entries that the live files gained since `offsets`, which move on.
fn appended_entries(
    dir: &Path,
    filter: &Filter,
    offsets: &mut std::collections::HashMap<PathBuf, u64>,
    after_ms: u64,
) -> Vec<Entry> {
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
        if let Some(text) = read_appended(&path, offset, len) {
            fresh.extend(matching_entries(&text, &source, filter, after_ms));
        }
    }
    fresh
}

/// The whole lines between `offset` and `len`; `offset` moves past them. A partial last line is read again next time.
fn read_appended(path: &Path, offset: &mut u64, len: u64) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    file.seek(SeekFrom::Start(*offset)).ok()?;
    let mut text = String::new();
    (&mut file)
        .take(len - *offset)
        .read_to_string(&mut text)
        .ok()?;
    let whole = text.rfind('\n').map_or(0, |i| i + 1);
    *offset += whole as u64;
    text.truncate(whole);
    Some(text)
}

fn matching_entries(text: &str, source: &str, filter: &Filter, after_ms: u64) -> Vec<Entry> {
    let mut found = Vec::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let entry = parse_line(line, source);
        if filter.matches(&Entry {
            ts_ms: entry.ts_ms.or(Some(after_ms)),
            ..entry.clone()
        }) {
            found.push(entry);
        }
    }
    found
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

/// Make a value fit to leave the machine: user text and credential keys become `[redacted]`, credentials and
/// token-shaped runs are scrubbed from every string, and the home directory becomes `~`.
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

/// One warning of the logs as it goes into the report: the fields and a clipped text.
fn warning_record(e: &Entry) -> Value {
    let mut v = json!({"ts": e.ts_ms.map(format_utc_ms), "lvl": e.level.as_str(), "comp": e.comp, "ev": e.ev});
    let text = e
        .fields
        .get("msg")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            // a structured event: its scalar fields, no free text beyond the engine's own reason strings
            e.fields
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ")
        });
    v["text"] = Value::String(redact::clip(&text, 300).to_owned());
    v
}

pub fn build_report(inputs: &ReportInputs, home: Option<&str>) -> Value {
    let warnings: Vec<Value> = inputs.warnings.iter().map(warning_record).collect();
    let mut report = json!({
        "report_version": 1,
        "created_utc": format_utc_ms(inputs.now_ms),
        "about": "Written locally by `leleka report`. It holds versions, settings, hardware, service health, request \
        statistics and recent warnings. It holds no prompts, no model output, no API key or token. Nothing was sent \
        anywhere; you decide whether to attach it.",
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
        "log_files": inputs
            .log_files
            .iter()
            .map(|(name, bytes)| json!({"file": name, "bytes": bytes}))
            .collect::<Vec<_>>(),
    });
    sanitize(&mut report, home);
    report
}
