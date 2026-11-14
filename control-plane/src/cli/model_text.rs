//! `model` commands on the tokenizer and the chat template: extract, tokenize, detokenize, render.

use std::{io::Read, path::Path};

use leleka_control_plane::prompt::{ChatInput, Json, pinned};
use leleka_control_plane::{BoxError, tokenizer, tokenizer_assets};

use super::args::{Outcome, flags, model_action};

/// Run the command in `args` if this group owns it; `Ok(false)` when it does not.
pub async fn run(args: &[String]) -> Result<bool, BoxError> {
    let Some((action, rest)) = model_action(args) else {
        return Ok(false);
    };
    if let Some(handled) = single_commands(action, rest) {
        return handled.map(|()| true);
    }
    match batch_commands(action, rest) {
        Some(handled) => handled.map(|()| true),
        None => Ok(false),
    }
}

fn single_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        ("extract-tokenizer", [path, flag, output]) if flags(&[(flag, "--output")]) => {
            Some(extract_tokenizer(path, output))
        }
        ("tokenize", [path, input]) => Some(tokenize(path, input, false)),
        ("tokenize", [path, input, flag]) if flags(&[(flag, "--special")]) => {
            Some(tokenize(path, input, true))
        }
        ("detokenize", [path, ids]) => Some(detokenize(path, ids)),
        _ => None,
    }
}

fn batch_commands(action: &str, rest: &[String]) -> Outcome {
    match (action, rest) {
        // Batch forms for the differential harness (scripts/offline/diff_tokenizer.py): one JSON value per line.
        ("pre-tokenize-batch", []) => Some(pre_tokenize_batch()),
        ("tokenize-batch", [path, flags_rest @ ..])
            if flags_rest.iter().all(|flag| flag == "--special") =>
        {
            Some(tokenize_batch(path, !flags_rest.is_empty()))
        }
        ("render-chat", []) => Some(render_chat()),
        ("detokenize-batch", [path]) => Some(detokenize_batch(path)),
        _ => None,
    }
}

fn extract_tokenizer(path: &str, output: &str) -> Result<(), BoxError> {
    let destination = tokenizer_assets::extract(Path::new(path), Path::new(output))?;
    println!("extracted {}", destination.display());
    Ok(())
}

/// Tokenize `input`, or all of standard input when `input` is `--stdin`.
fn tokenize(path: &str, input: &str, special: bool) -> Result<(), BoxError> {
    let tokenizer = tokenizer::Tokenizer::from_assets(Path::new(path))?;
    let ids = if input == "--stdin" {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text)?;
        tokenizer.encode(&text, special)?
    } else {
        tokenizer.encode(input, special)?
    };
    println!("{}", serde_json::to_string(&ids)?);
    Ok(())
}

fn detokenize(path: &str, ids: &str) -> Result<(), BoxError> {
    let tokenizer = tokenizer::Tokenizer::from_assets(Path::new(path))?;
    let ids = if ids.is_empty() {
        Vec::new()
    } else {
        ids.split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?
    };
    println!("{}", serde_json::to_string(&tokenizer.decode(&ids)?)?);
    Ok(())
}

fn pre_tokenize_batch() -> Result<(), BoxError> {
    for line in std::io::stdin().lines() {
        let text: String = serde_json::from_str(&line?)?;
        let pieces = tokenizer::pre_tokenize(&text);
        println!("{}", serde_json::to_string(&pieces.ok())?);
    }
    Ok(())
}

fn tokenize_batch(path: &str, special: bool) -> Result<(), BoxError> {
    let tokenizer = tokenizer::Tokenizer::from_assets(Path::new(path))?;
    for line in std::io::stdin().lines() {
        let text: String = serde_json::from_str(&line?)?;
        let ids = tokenizer.encode(&text, special).ok();
        println!("{}", serde_json::to_string(&ids)?);
    }
    Ok(())
}

fn detokenize_batch(path: &str) -> Result<(), BoxError> {
    let tokenizer = tokenizer::Tokenizer::from_assets(Path::new(path))?;
    for line in std::io::stdin().lines() {
        let ids: Vec<u32> = serde_json::from_str(&line?)?;
        println!("{}", serde_json::to_string(&tokenizer.decode(&ids).ok())?);
    }
    Ok(())
}

/// The array under `key` of a chat request, if it is one.
fn request_array<'a>(request: &'a Json, key: &str) -> Option<&'a [Json]> {
    match request.get(key) {
        Some(Json::Array(items)) => Some(items.as_slice()),
        _ => None,
    }
}

/// The template keyword arguments of a chat request.
fn request_kwargs(request: &Json) -> Vec<(&str, Json)> {
    match request.get("kwargs") {
        Some(Json::Object(fields)) => fields
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect(),
        _ => Vec::new(),
    }
}

/// JSON lines {"messages": [...], "tools": [...]|null, "add_generation_prompt": true, "kwargs": {...}} ->
/// {"ok": "<prompt>"} or {"error": "<message>"}: the pinned chat template, for scripts/offline/diff_chat_template.py.
fn render_chat() -> Result<(), BoxError> {
    for line in std::io::stdin().lines() {
        let request: Json = serde_json::from_str(&line?)?;
        let rendered = pinned().render(&ChatInput {
            messages: request_array(&request, "messages").unwrap_or(&[]),
            tools: request_array(&request, "tools"),
            add_generation_prompt: !matches!(
                request.get("add_generation_prompt"),
                Some(Json::Bool(false))
            ),
            kwargs: request_kwargs(&request),
        });
        println!(
            "{}",
            match rendered {
                Ok(text) => serde_json::json!({"ok": text}),
                Err(message) => serde_json::json!({"error": message}),
            }
        );
    }
    Ok(())
}
