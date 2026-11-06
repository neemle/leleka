//! `leleka verify`: the quick offline check and the full verification against a running engine.

#[allow(unused_imports)]
use super::*;

/// `leleka verify`: full hashing of both shards and the archive, in parallel, against the pinned digests; renews the
/// stamps (`STATE/stamps/engine`) that let the next start skip the hashing. Nothing is loaded and no GPU is touched.
/// `leleka verify --quick`: the health of the installation without reading the model. Reports, from what is on disk and what the
/// service says: whether each model file is stamped as verified in its present state (a stamped file is not hashed again at a start),
/// whether the service runs and answers, how old and how restarted it is, and how big the logs are. Exit 0 only when all is well.
pub(super) async fn verify_quick(opts: &UpOptions) -> i32 {
    use leleka_model_format::verify_stamp::{FileIdentity, VerifyStamps};
    let paths = opts.dirs.paths();
    let config = match crate::config::RunConfig::read(&paths.run_config()) {
        Ok(config) => config,
        Err(message) => {
            eprintln!("leleka: {message}");
            return 2;
        }
    };
    let stamps = VerifyStamps::new(paths.engine_stamps(), false);
    let mut problems: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let decode = |hex_text: &str| {
        let mut out = [0u8; 32];
        hex::decode_to_slice(hex_text, &mut out).ok().map(|()| out)
    };
    let identity_of = |path: &std::path::Path| {
        std::fs::File::open(path)
            .and_then(|f| f.metadata())
            .ok()
            .and_then(|m| FileIdentity::of(&m))
    };
    println!(
        "model files (a file that matched its pinned digest and is unchanged is not hashed again at a start):"
    );
    for index in 0..2 {
        let path = paths.shard(index);
        let state = match (
            decode(crate::profile::SHARD_SHA256_HEX[index]),
            identity_of(&path),
        ) {
            (_, None) => {
                problems.push(format!("shard {index} is missing: {}", path.display()));
                "MISSING"
            }
            (Some(digest), Some(id)) if stamps.trusts("gguf", &digest, &id) => {
                "stamped (verified in its present state)"
            }
            _ => {
                notes.push(format!("shard {index} is not stamped: the next start hashes it (minutes); `leleka verify` renews the stamp"));
                "not stamped"
            }
        };
        println!("  shard {index}: {state}  {}", path.display());
    }
    let kar = paths.kar();
    let kar_state = match identity_of(&kar) {
        _ if config.profile.kar_source == crate::profile::KarSource::None => {
            "not used (kar_source none)".to_owned()
        }
        None => {
            problems.push(format!("the archive is missing: {}", kar.display()));
            "MISSING".to_owned()
        }
        Some(id) if id.size != crate::profile::ARCHIVE_BYTES => {
            problems.push(format!(
                "the archive has {} bytes, the pinned archive {}",
                id.size,
                crate::profile::ARCHIVE_BYTES
            ));
            "WRONG SIZE".to_owned()
        }
        Some(id) if stamps.trusts("kar-source", &crate::profile::archive_sha256(), &id) => {
            "stamped (verified in its present state)".to_owned()
        }
        Some(_) => {
            notes.push("the archive is not stamped: the next start of the engine hashes the sealed copy (about a minute)".into());
            "not stamped".to_owned()
        }
    };
    println!("  archive: {kar_state}  {}", kar.display());
    let api = config.ports.api.clone();
    let supervisor: Option<Value> = std::fs::read_to_string(paths.status_file())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let ready = steps::probe_ready_at(&paths, &api).await;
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
        problems.push("the API does not answer /ready".into());
    }
    if let Some(s) = &supervisor {
        let age = unix_now().saturating_sub(s["updated_unix"].as_u64().unwrap_or(0));
        if age > 120 && !matches!(s["phase"].as_str(), Some("stopped" | "failed")) {
            problems.push(format!(
                "the supervisor's status is {age} s old: it is not running"
            ));
        }
        if s["phase"].as_str() == Some("failed") {
            problems.push(format!(
                "the supervisor failed: {}",
                s["message"].as_str().unwrap_or("")
            ));
        }
    }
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
    let recent = crate::logview::recent_requests(&paths.logs(), 200);
    let failed = recent
        .iter()
        .filter(|r| matches!(r["fin"].as_str(), Some("error" | "rejected")))
        .count();
    if recent.len() >= 10 && failed * 5 > recent.len() {
        notes.push(format!("{failed} of the last {} requests failed or were rejected: see `leleka logs --level warn --since 1h`", recent.len()));
    }
    for note in &notes {
        println!("note: {note}");
    }
    if problems.is_empty() {
        println!("health: OK");
        0
    } else {
        for problem in &problems {
            println!("PROBLEM: {problem}");
        }
        println!("health: NOT OK");
        1
    }
}

pub(super) async fn verify(opts: UpOptions) -> i32 {
    use crate::{config::RUNTIME_TOKEN_ENV, facts::parse_env_file, profile::KarSource};
    if opts.quick {
        return verify_quick(&opts).await;
    }
    use leleka_model_format::verify_stamp::{FileIdentity, VerifyStamps, sha256_of_file};
    let paths = opts.dirs.paths();
    let config = match crate::config::RunConfig::read(&paths.run_config()) {
        Ok(config) => config,
        Err(message) => {
            eprintln!("leleka: {message}");
            return 2;
        }
    };
    let stamp_dir = paths.engine_stamps();
    if let Err(error) = std::fs::create_dir_all(&stamp_dir) {
        eprintln!("leleka: cannot create {}: {error}", stamp_dir.display());
        return 1;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&stamp_dir, std::fs::Permissions::from_mode(0o700));
    }
    let env = std::fs::read_to_string(paths.env_file())
        .map(|text| parse_env_file(&text))
        .unwrap_or_default();
    let Some(token) = env.get(RUNTIME_TOKEN_ENV).cloned() else {
        eprintln!(
            "leleka: {} has no {RUNTIME_TOKEN_ENV}; run `leleka up`",
            paths.env_file().display()
        );
        return 2;
    };
    // The expert tier's table is 192 KiB: checked first, loudly, because losing it is a silent large slowdown.
    let tier = crate::expert_profile::tier_report(&config, &paths.dirs.assets);
    say(&tier.line());
    let tier_failed = !tier.on && !tier.opted_out && config.profile.expert_profile.is_some();
    let started = std::time::Instant::now();
    say(
        "hashing both shards (and the archive, when it is a file) in full, in parallel; this renews the stamps",
    );
    let engine = tokio::process::Command::new(paths.bin("leleka-inference"))
        .args(config.verify_args(true))
        .env(RUNTIME_TOKEN_ENV, token)
        .env_remove("HF_TOKEN")
        .stdin(std::process::Stdio::null())
        .status();
    // A sealed-memfd profile cannot hand the engine the file (it must be read-only and owned); the archive file is
    // hashed here instead, against the pinned digest, and stamped for the supervisor (kind `kar-source`).
    let archive = tokio::task::spawn_blocking({
        let kar = paths.kar();
        let memfd = config.profile.kar_source == KarSource::Memfd;
        let stamps = VerifyStamps::new(stamp_dir.clone(), true);
        move || -> Result<Option<f64>, String> {
            if !memfd {
                return Ok(None);
            }
            let begun = std::time::Instant::now();
            let file = std::fs::File::open(&kar)
                .map_err(|e| format!("cannot open {}: {e}", kar.display()))?;
            let before = file.metadata().ok().and_then(|m| FileIdentity::of(&m));
            let digest =
                sha256_of_file(&file).map_err(|e| format!("cannot read {}: {e}", kar.display()))?;
            if digest != crate::profile::archive_sha256() {
                return Err(format!(
                    "{} does not match the pinned archive digest",
                    kar.display()
                ));
            }
            let after = file.metadata().ok().and_then(|m| FileIdentity::of(&m));
            if let (Some(before), true) = (before, before == after) {
                stamps
                    .record("kar-source", &crate::profile::archive_sha256(), &before)
                    .map_err(|e| format!("cannot record the archive stamp: {e}"))?;
            }
            Ok(Some(begun.elapsed().as_secs_f64()))
        }
    });
    let (engine, archive) = tokio::join!(engine, archive);
    let mut code = 0;
    match engine {
        Ok(status) if status.success() => {}
        Ok(status) => {
            eprintln!(
                "leleka: the engine's verification failed ({status}); a file does not match its pinned digest"
            );
            code = 1;
        }
        Err(error) => {
            eprintln!(
                "leleka: cannot run {}: {error}",
                paths.bin("leleka-inference").display()
            );
            code = 1;
        }
    }
    match archive {
        Ok(Ok(Some(seconds))) => say(&format!(
            "archive file matches the pinned SHA-256 ({seconds:.1}s); stamped"
        )),
        Ok(Ok(None)) => {}
        Ok(Err(message)) => {
            eprintln!("leleka: {message}");
            code = 1;
        }
        Err(error) => {
            eprintln!("leleka: archive verification failed to run: {error}");
            code = 1;
        }
    }
    if tier_failed {
        eprintln!(
            "leleka: the expert profile is missing or does not match its pinned digest; rerun `leleka up` (or pass --no-expert-tier to accept the slower decode)"
        );
        code = 1;
    }
    say(&format!(
        "verification {} in {:.1}s",
        if code == 0 { "passed" } else { "FAILED" },
        started.elapsed().as_secs_f32()
    ));
    code
}
