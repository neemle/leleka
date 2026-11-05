//! Moved out of the parent module by STRA-338: fn counter, fn gauge, fn labelled_counter, fn labelled, fn escape, fn format_value ....

#[allow(unused_imports)]
use super::*;

pub(super) const fn counter(
    name: &'static str,
    help: &'static str,
    from: &'static str,
    scale: f64,
) -> Series {
    Series {
        name,
        kind: Kind::Counter,
        help,
        from,
        scale,
        label: None,
    }
}
pub(super) const fn gauge(
    name: &'static str,
    help: &'static str,
    from: &'static str,
    scale: f64,
) -> Series {
    Series {
        name,
        kind: Kind::Gauge,
        help,
        from,
        scale,
        label: None,
    }
}
pub(super) const fn labelled_counter(
    name: &'static str,
    help: &'static str,
    from: &'static str,
    label: (&'static str, &'static str),
) -> Series {
    Series {
        name,
        kind: Kind::Counter,
        help,
        from,
        scale: 1.0,
        label: Some(label),
    }
}
pub(super) const fn labelled(
    name: &'static str,
    help: &'static str,
    from: &'static str,
    label: (&'static str, &'static str),
) -> Series {
    Series {
        name,
        kind: Kind::Gauge,
        help,
        from,
        scale: 1.0,
        label: Some(label),
    }
}

pub(super) fn escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('"', "\\\"")
}

pub(super) fn format_value(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

/// Render the `/metrics` document. `model` (when the document has one) labels `leleka_info`.
pub fn render(document: &Value) -> String {
    let mut out = String::new();
    let mut described: Vec<&str> = Vec::new();
    for series in SERIES {
        let Some(raw) = document.pointer(series.from) else {
            continue;
        };
        let value = match raw {
            Value::Bool(flag) => f64::from(u8::from(*flag)),
            other => match other.as_f64() {
                Some(number) if number.is_finite() => number * series.scale,
                _ => continue,
            },
        };
        if !described.contains(&series.name) {
            described.push(series.name);
            let kind = if series.kind == Kind::Counter {
                "counter"
            } else {
                "gauge"
            };
            let _ = writeln!(out, "# HELP {} {}", series.name, series.help);
            let _ = writeln!(out, "# TYPE {} {kind}", series.name);
        }
        match series.label {
            Some((name, label)) => {
                let _ = writeln!(
                    out,
                    "{}{{{name}=\"{label}\"}} {}",
                    series.name,
                    format_value(value)
                );
            }
            None => {
                let _ = writeln!(out, "{} {}", series.name, format_value(value));
            }
        }
    }
    if let Some(phase) = document.pointer("/telemetry/phase").and_then(Value::as_str) {
        let _ = writeln!(
            out,
            "# HELP leleka_engine_phase 1 for the phase the engine is in."
        );
        let _ = writeln!(out, "# TYPE leleka_engine_phase gauge");
        for candidate in PHASES {
            let _ = writeln!(
                out,
                "leleka_engine_phase{{phase=\"{candidate}\"}} {}",
                u8::from(candidate == phase)
            );
        }
    }
    if let Some(mask) = document
        .pointer("/telemetry/gpu/throttle_reasons")
        .and_then(Value::as_u64)
    {
        // The reasons that cost speed, one-hot (the full mask is `leleka_gpu_throttle_reasons`).
        let _ = writeln!(
            out,
            "# HELP leleka_gpu_throttled 1 while the driver holds the GPU clocks down for this reason."
        );
        let _ = writeln!(out, "# TYPE leleka_gpu_throttled gauge");
        for (bit, reason) in THROTTLE_REASONS {
            let _ = writeln!(
                out,
                "leleka_gpu_throttled{{reason=\"{reason}\"}} {}",
                u8::from(mask & bit != 0)
            );
        }
    }
    let _ = writeln!(out, "# HELP leleka_info The served model.");
    let _ = writeln!(out, "# TYPE leleka_info gauge");
    let model = document.get("model").and_then(Value::as_str).unwrap_or("");
    let _ = writeln!(out, "leleka_info{{model=\"{}\"}} 1", escape(model));
    crate::request_log::render_prometheus(&mut out);
    out
}

/// Whether a request asks for the text exposition: `?format=prometheus` (or `openmetrics`/`text`), or an `Accept` that lists
/// `text/plain` or OpenMetrics (what a Prometheus scraper sends) and does not ask for JSON first.
pub fn wanted(query: Option<&str>, accept: Option<&str>) -> bool {
    if let Some(query) = query {
        for pair in query.split('&') {
            if let Some(("format", value)) = pair.split_once('=') {
                return matches!(value, "prometheus" | "openmetrics" | "text");
            }
        }
    }
    let Some(accept) = accept else { return false };
    let accept = accept.to_ascii_lowercase();
    let text = accept
        .find("text/plain")
        .or_else(|| accept.find("openmetrics-text"));
    let json = accept.find("application/json");
    match (text, json) {
        (Some(text), Some(json)) => text < json,
        (Some(_), None) => true,
        _ => false,
    }
}
