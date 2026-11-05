//! Moved out of the parent module by STRA-338: fn legacy_level, fn parse_line, fn render_entry, fn generations, fn sources_in, fn for_each_line ....

#[allow(unused_imports)]
use super::*;

pub(super) fn legacy_level(raw: &str) -> Level {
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
    pub(super) fn matches(&self, entry: &Entry) -> bool {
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
