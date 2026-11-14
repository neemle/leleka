//! A case of `output_cases.json` as the events a scripted worker sends.
//!
//! A script is a list of parts: `@name` is the special token `name`, `%N` the token with id `N`, `~name` an extra
//! token of the vocabulary (see `vocab::EXTRA`), anything else is text as byte-level tokens.

use serde_json::Value;
use leleka_control_plane::wire::{Done, Event, Finish};

use crate::vocab::Codecs;

/// How the worker's events end.
pub enum End {
    Done(Finish),
    /// The worker reports a failure after the tokens.
    Fail(String),
    /// The worker closes its side after the tokens without a `DONE` or an error.
    Close,
    /// The worker reports `DONE` before the first token.
    DoneFirst,
    /// The worker reports a failure after the tokens and their `DONE`.
    ErrorAfterDone(String),
}

pub struct Case {
    pub name: String,
    pub gptoss: bool,
    pub request: Value,
    pub script: Vec<String>,
    pub end: End,
    pub recovery: bool,
    pub reasoning_tokens: Option<u64>,
    /// The generated count the worker reports, when it is not the number of tokens sent.
    pub generated: Option<u64>,
}

fn end_of(word: &str) -> End {
    match word {
        "stop" => End::Done(Finish::Stop),
        "length" => End::Done(Finish::Length),
        "cancel" => End::Done(Finish::Cancel),
        "close" => End::Close,
        "done-first" => End::DoneFirst,
        other if other.starts_with("error-after-done:") => {
            End::ErrorAfterDone(other.strip_prefix("error-after-done:").unwrap().to_owned())
        }
        other => End::Fail(other.strip_prefix("fail:").unwrap().to_owned()),
    }
}

fn case_of(value: &Value) -> Case {
    let strings = |key: &str| -> Vec<String> {
        value[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|part| part.as_str().unwrap().to_owned())
            .collect()
    };
    Case {
        name: value["name"].as_str().unwrap().to_owned(),
        gptoss: value["family"] == "gptoss",
        request: value["request"].clone(),
        script: strings("script"),
        end: end_of(value["end"].as_str().unwrap()),
        recovery: value["recovery"].as_bool().unwrap_or(false),
        reasoning_tokens: value["reasoning_tokens"].as_u64(),
        generated: value["generated"].as_u64(),
    }
}

/// Every case of the file, in its order.
pub fn load_cases(text: &str) -> Vec<Case> {
    let cases: Value = serde_json::from_str(text).unwrap();
    cases.as_array().unwrap().iter().map(case_of).collect()
}

fn text_ids(codecs: &Codecs, gptoss: bool, text: &str) -> Vec<u32> {
    if gptoss {
        codecs.gptoss_vocabulary.encode(text, false)
    } else {
        codecs.qwen.encode(text, false).unwrap()
    }
}

fn special_id(codecs: &Codecs, gptoss: bool, name: &str) -> u32 {
    if gptoss {
        codecs.gptoss_vocabulary.token_id(name).unwrap()
    } else {
        codecs.qwen.special_id(name).unwrap()
    }
}

/// The token ids of a case's script under its family.
pub fn script_ids(case: &Case, codecs: &Codecs) -> Vec<u32> {
    let mut ids = Vec::new();
    for part in &case.script {
        if let Some(name) = part.strip_prefix('@') {
            ids.push(special_id(codecs, case.gptoss, name));
        } else if let Some(id) = part.strip_prefix('%') {
            ids.push(id.parse().unwrap());
        } else if let Some(name) = part.strip_prefix('~') {
            ids.push(codecs.extra_id(case.gptoss, name));
        } else {
            ids.extend(text_ids(codecs, case.gptoss, part));
        }
    }
    ids
}

pub fn done_event(generated: u64, finish: Finish) -> Done {
    Done {
        generated,
        prompt_tokens: 9,
        prompt_ms: 1.0,
        decode_ms: 2.0,
        finish,
        drafts_accepted: None,
        drafts_offered: None,
        reused: None,
        expert_hits: None,
        expert_lookups: None,
    }
}

/// The tokens a worker sends, one event each.
pub fn token_events(ids: &[u32]) -> Vec<Result<Event, String>> {
    ids.iter().map(|id| Ok(Event::Token(*id))).collect()
}

/// The events a worker sends for a case: its tokens and the way they end.
pub fn worker_events(case: &Case, codecs: &Codecs) -> Vec<Result<Event, String>> {
    let ids = script_ids(case, codecs);
    let mut events = token_events(&ids);
    let generated = case.generated.unwrap_or(ids.len() as u64);
    let done = |finish| Ok(Event::Done(done_event(generated, finish)));
    match &case.end {
        End::Done(finish) => events.push(done(*finish)),
        End::Fail(message) => events.push(Err(message.clone())),
        End::Close => {}
        End::DoneFirst => events.insert(0, done(Finish::Stop)),
        End::ErrorAfterDone(message) => {
            events.push(done(Finish::Stop));
            events.push(Err(message.clone()));
        }
    }
    events
}
