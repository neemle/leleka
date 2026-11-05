//! Moved out of the parent module by STRA-338: fn civil_date, impl PromptDate, fn days_in_month, fn set_prompt_date, fn today, fn instruction_texts ....

#[allow(unused_imports)]
use super::*;

/// `YYYY-MM-DD` (UTC) for a count of seconds since the Unix epoch.
pub(in super::super) fn civil_date(seconds: u64) -> String {
    // days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's algorithm)
    let days = (seconds / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

impl PromptDate {
    /// `utc`, `none` or a date `YYYY-MM-DD`.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim() {
            "utc" => Ok(Self::Utc),
            "none" => Ok(Self::None),
            date => {
                let parts: Vec<&str> = date.split('-').collect();
                let number = |part: &str, digits: usize| {
                    (part.len() == digits && part.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| part.parse::<u32>().ok())
                        .flatten()
                };
                if let [year, month, day] = parts[..]
                    && let (Some(year), Some(month), Some(day)) =
                        (number(year, 4), number(month, 2), number(day, 2))
                    && (1..=12).contains(&month)
                    && (1..=days_in_month(year, month)).contains(&day)
                {
                    return Ok(Self::Fixed(date.to_owned()));
                }
                Err(format!(
                    "prompt_date must be utc, none or a date YYYY-MM-DD, not {text:?}"
                ))
            }
        }
    }
}

pub(super) fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Choose the date mode for the rest of the process (once, at start; later calls are ignored).
pub fn set_prompt_date(mode: PromptDate) {
    let _ = PROMPT_DATE.set(mode);
}

pub(super) fn today() -> String {
    civil_date(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    )
}

/// Instruction texts for the developer message: the request's instructions, then the constraints that
/// `tool_choice`, `parallel_tool_calls` and `text.format` put on this response.
pub(super) fn instruction_texts(request: &CreateRequest) -> Vec<String> {
    let mut texts = Vec::new();
    if let Some(instructions) = &request.instructions {
        texts.push(instructions.clone());
    }
    if let Some(name) = request.forced_tool() {
        texts.push(format!(
            "Call exactly one function in this response: {name}. Do not call any other tool."
        ));
    } else if request.tools_required() {
        texts.push("Call at least one tool in this response.".to_owned());
    }
    if let Some(allowed) = request.allowed_tools() {
        texts.push(if allowed.is_empty() {
            "Do not call any tools in this response.".to_owned()
        } else {
            format!(
                "Only these tools may be called in this response: {}. Do not call any other tool.",
                serde_json::to_string(allowed).expect("selector serialization")
            )
        });
    }
    if request.parallel_tool_calls == Some(false)
        && !request.tools_disabled()
        && !request.tools.is_empty()
    {
        texts.push("Use at most one tool call in this response.".to_owned());
    }
    if let Some(options) = &request.text {
        let instruction = match &options.format {
            TextFormat::Text => None,
            TextFormat::JsonObject => Some("Return exactly one JSON object as your final text response. Do not add Markdown fences or commentary.".to_owned()),
            TextFormat::JsonSchema { schema, .. } => Some(format!("Return exactly one JSON object matching this JSON Schema as your final text response. Do not add Markdown fences or commentary.\nJSON Schema: {schema}")),
        };
        if let Some(mut instruction) = instruction {
            if !request.tools_disabled() && !request.tools.is_empty() {
                instruction.push_str(" Function calls still use the tool-call channel; this JSON requirement applies to your final text answer after any necessary tool results.");
            }
            texts.push(instruction);
        }
    }
    texts
}

pub(super) fn message_text(item: &Value) -> Result<String, String> {
    match item.get("content") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if !matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("input_text" | "output_text")
                ) {
                    return Err("only text content parts are supported".into());
                }
                text.push_str(
                    part.get("text")
                        .and_then(Value::as_str)
                        .ok_or("text part needs text")?,
                );
            }
            Ok(text)
        }
        _ => Err("input message needs text content".into()),
    }
}

pub(super) fn reasoning_text(item: &Value) -> Result<String, String> {
    if item.get("encrypted_content").is_some_and(|v| !v.is_null()) {
        return Err("encrypted reasoning replay is not supported".into());
    }
    let parts = item
        .get("content")
        .and_then(Value::as_array)
        .ok_or("reasoning replay requires raw reasoning_text content")?;
    let mut text = String::new();
    for part in parts {
        if part.get("type").and_then(Value::as_str) != Some("reasoning_text") {
            return Err("reasoning replay requires reasoning_text parts".into());
        }
        text.push_str(
            part.get("text")
                .and_then(Value::as_str)
                .ok_or("reasoning_text needs text")?,
        );
    }
    Ok(text)
}

pub(super) fn output_text(item: &Value) -> Result<String, String> {
    match item.get("output") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => Ok(parts
            .iter()
            .map(|part| {
                if part["type"] != "input_text" {
                    return Err("tool output supports only input_text content parts");
                }
                part["text"].as_str().ok_or("tool output part needs text")
            })
            .collect::<Result<Vec<_>, _>>()?
            .join("\n")),
        _ => Err("tool output needs text or input_text parts".into()),
    }
}
