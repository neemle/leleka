use std::{env, fs, process::ExitCode};

use serde::Deserialize;
use strata_control::responses::{CreateRequest, OutputItem, ResponseTrace, Usage};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    request: CreateRequest,
    items: Vec<OutputItem>,
    usage: Usage,
    id: String,
    created_at: u64,
    completed_at: u64,
}

fn main() -> ExitCode {
    if let Err(error) = run() {
        eprintln!("replay-responses: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let first = args
        .next()
        .ok_or("usage: replay-responses [--sse] FIXTURE.json")?;
    let (sse, path) = if first == "--sse" {
        (
            true,
            args.next()
                .ok_or("usage: replay-responses [--sse] FIXTURE.json")?,
        )
    } else {
        (false, first)
    };
    if args.next().is_some() {
        return Err("usage: replay-responses [--sse] FIXTURE.json".to_owned());
    }
    let source = fs::read_to_string(&path).map_err(|error| format!("{path}: {error}"))?;
    let fixture: Fixture = serde_json::from_str(&source)
        .map_err(|error| format!("invalid fixture {path}: {error}"))?;
    let trace = ResponseTrace::build(
        &fixture.request,
        &fixture.items,
        fixture.usage,
        &fixture.id,
        fixture.created_at,
        fixture.completed_at,
    )?;
    if sse {
        for frame in trace.sse_frames() {
            print!("{frame}");
        }
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&trace.response).map_err(|error| error.to_string())?
        );
    }
    Ok(())
}
