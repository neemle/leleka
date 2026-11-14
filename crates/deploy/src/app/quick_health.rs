//! The sections of `leleka verify --quick`: model files, service, logs and requests.

use super::{Value, render_supervisor, steps, unix_now};
use crate::{config::RunConfig, layout::Paths, profile::KarSource};
use leleka_model_format::verify_stamp::{FileIdentity, VerifyStamps};
use std::path::Path;

/// What the quick check found: problems fail it, notes are only shown.
#[derive(Default)]
pub(super) struct Health {
    problems: Vec<String>,
    notes: Vec<String>,
}

impl Health {
    fn problem(&mut self, text: String) {
        self.problems.push(text);
    }

    fn wrong_archive_size(&mut self, size: u64) {
        let pinned = crate::profile::ARCHIVE_BYTES;
        self.problem(format!(
            "the archive has {size} bytes, the pinned archive {pinned}"
        ));
    }

    /// Print the notes and the verdict; the exit code (0 only when there is no problem).
    pub(super) fn conclude(&self) -> i32 {
        for note in &self.notes {
            println!("note: {note}");
        }
        if self.problems.is_empty() {
            println!("health: OK");
            0
        } else {
            for problem in &self.problems {
                println!("PROBLEM: {problem}");
            }
            println!("health: NOT OK");
            1
        }
    }
}

fn decode_digest(hex_text: &str) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(hex_text, &mut out).ok().map(|()| out)
}

fn identity_of(path: &Path) -> Option<FileIdentity> {
    std::fs::File::open(path)
        .and_then(|f| f.metadata())
        .ok()
        .and_then(|m| FileIdentity::of(&m))
}

pub(super) fn report_model_files(paths: &Paths, config: &RunConfig, health: &mut Health) {
    let stamps = VerifyStamps::new(paths.engine_stamps(), false);
    println!(
        "model files (a file that matched its pinned digest and is unchanged is not hashed again at a start):"
    );
    for index in 0..2 {
        report_shard(paths, &stamps, index, health);
    }
    let kar = paths.kar();
    let kar_state = archive_state(&kar, config, &stamps, health);
    println!("  archive: {kar_state}  {}", kar.display());
}

fn report_shard(paths: &Paths, stamps: &VerifyStamps, index: usize, health: &mut Health) {
    let path = paths.shard(index);
    let state = match (
        decode_digest(crate::profile::SHARD_SHA256_HEX[index]),
        identity_of(&path),
    ) {
        (_, None) => {
            health
                .problems
                .push(format!("shard {index} is missing: {}", path.display()));
            "MISSING"
        }
        (Some(digest), Some(id)) if stamps.trusts("gguf", &digest, &id) => {
            "stamped (verified in its present state)"
        }
        _ => {
            health.notes.push(format!(
                concat!(
                    "shard {index} is not stamped: the next start hashes it (minutes); ",
                    "`leleka verify` renews the stamp"
                ),
                index = index
            ));
            "not stamped"
        }
    };
    println!("  shard {index}: {state}  {}", path.display());
}

const ARCHIVE_NOT_STAMPED: &str = concat!(
    "the archive is not stamped: the next start of the engine hashes the sealed copy ",
    "(about a minute)"
);

fn archive_state(
    kar: &Path,
    config: &RunConfig,
    stamps: &VerifyStamps,
    health: &mut Health,
) -> String {
    match identity_of(kar) {
        _ if config.profile.kar_source == KarSource::None => {
            "not used (kar_source none)".to_owned()
        }
        None => {
            health.problem(format!("the archive is missing: {}", kar.display()));
            "MISSING".to_owned()
        }
        Some(id) if id.size != crate::profile::ARCHIVE_BYTES => {
            health.wrong_archive_size(id.size);
            "WRONG SIZE".to_owned()
        }
        Some(id) if stamps.trusts("kar-source", &crate::profile::archive_sha256(), &id) => {
            "stamped (verified in its present state)".to_owned()
        }
        Some(_) => {
            health.notes.push(ARCHIVE_NOT_STAMPED.into());
            "not stamped".to_owned()
        }
    }
}

/// The supervisor status file, the answer of `/ready` and what they say about the service.
pub(super) async fn report_service(paths: &Paths, config: &RunConfig, health: &mut Health) {
    let api = config.ports.api.clone();
    let supervisor: Option<Value> = std::fs::read_to_string(paths.status_file())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let ready = steps::probe_ready_at(paths, &api).await;
    println!("service:");
    match &supervisor {
        Some(s) => print!(
            "  {}",
            render_supervisor(s, unix_now())
                .replace('\n', "\n  ")
                .trim_end_matches(' ')
        ),
        None => println!(
            "  no status file in {} (the service has not run)",
            paths.run_dir().display()
        ),
    }
    println!("  API answers /ready: {}", if ready { "yes" } else { "NO" });
    if !ready {
        health
            .problems
            .push("the API does not answer /ready".into());
    }
    if let Some(s) = &supervisor {
        check_supervisor(s, health);
    }
}

fn check_supervisor(s: &Value, health: &mut Health) {
    let age = unix_now().saturating_sub(s["updated_unix"].as_u64().unwrap_or(0));
    if age > 120 && !matches!(s["phase"].as_str(), Some("stopped" | "failed")) {
        health.problems.push(format!(
            "the supervisor's status is {age} s old: it is not running"
        ));
    }
    if s["phase"].as_str() == Some("failed") {
        health.problems.push(format!(
            "the supervisor failed: {}",
            s["message"].as_str().unwrap_or("")
        ));
    }
}

/// The size of the logs and the recent requests, with a note when too many of them failed.
pub(super) fn report_logs_and_requests(paths: &Paths, config: &RunConfig, health: &mut Health) {
    let log_bytes = crate::logs::total_bytes(&paths.logs());
    println!(
        "  logs: {} MiB in {} (rotated at {} MiB per file, {} generations)",
        log_bytes >> 20,
        paths.logs().display(),
        config.logs.limit_mib,
        config.logs.keep
    );
    match crate::logview::recent_requests_line(&paths.logs(), leleka_obs::now_ms()) {
        Some(line) => println!("  {line}"),
        None => println!(
            "  requests: no request record yet in {} (`leleka logs --source requests`)",
            paths.logs().join("requests.log").display()
        ),
    }
    note_failed_requests(health, &crate::logview::recent_requests(&paths.logs(), 200));
}

/// A note when a fifth or more of the last requests (at least ten were made) failed or were rejected.
fn note_failed_requests(health: &mut Health, recent: &[Value]) {
    let failed = recent
        .iter()
        .filter(|r| matches!(r["fin"].as_str(), Some("error" | "rejected")))
        .count();
    if recent.len() >= 10 && failed * 5 > recent.len() {
        health.notes.push(format!(
            concat!(
                "{failed} of the last {} requests failed or were rejected: ",
                "see `leleka logs --level warn --since 1h`"
            ),
            recent.len(),
            failed = failed
        ));
    }
}
