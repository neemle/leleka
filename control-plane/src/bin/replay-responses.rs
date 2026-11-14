use std::{env, fs, process::ExitCode};

use serde::Deserialize;
use leleka_control_plane::responses::{
    CreateRequest, OutputItem, ResponseIdentity, ResponseTrace, Usage,
};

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

const USAGE: &str = "usage: replay-responses [--sse] FIXTURE.json";

/// The `--sse` flag and the fixture path from the command line.
fn parse_args() -> Result<(bool, String), String> {
    let mut args = env::args().skip(1);
    let first = args.next().ok_or(USAGE)?;
    let (sse, path) = if first == "--sse" {
        (true, args.next().ok_or(USAGE)?)
    } else {
        (false, first)
    };
    if args.next().is_some() {
        return Err(USAGE.to_owned());
    }
    Ok((sse, path))
}

fn run() -> Result<(), String> {
    let (sse, path) = parse_args()?;
    let source = fs::read_to_string(&path).map_err(|error| format!("{path}: {error}"))?;
    let fixture: Fixture = serde_json::from_str(&source)
        .map_err(|error| format!("invalid fixture {path}: {error}"))?;
    let identity = ResponseIdentity::new(&fixture.id, fixture.created_at, fixture.completed_at);
    let trace = ResponseTrace::build(&fixture.request, &fixture.items, fixture.usage, identity)?;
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
