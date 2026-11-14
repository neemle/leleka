//! `leleka verify`: the quick offline check and the full verification against a running engine.

use leleka_obs::time::{Clock as _, SystemClock};
use super::quick_health::{Health, report_logs_and_requests, report_model_files, report_service};
use super::{PathBuf, UpOptions, say};
use crate::{config::RunConfig, layout::Paths};
use leleka_model_format::verify_stamp::{FileIdentity, VerifyStamps, sha256_of_file};
use std::path::Path;

/// The run configuration of the installation, or the exit code of the refusal (already printed).
fn read_run_config(paths: &Paths) -> Result<RunConfig, i32> {
    RunConfig::read(&paths.run_config()).map_err(|message| {
        eprintln!("leleka: {message}");
        2
    })
}

/// `leleka verify`: full hashing of both shards and the archive, in parallel, against the pinned digests; renews the
/// stamps (`STATE/stamps/engine`) that let the next start skip the hashing. Nothing is loaded and no GPU is touched.
/// `leleka verify --quick`: the health of the installation without reading the model. Reports, from what is on disk and
/// what the service says: whether each model file is stamped as verified in its present state (a stamped file is not
/// hashed again at a start), whether the service runs and answers, how old and how restarted it is, and how big the
/// logs are. Exit 0 only when all is well.
pub(super) async fn verify_quick(opts: &UpOptions) -> i32 {
    let paths = opts.dirs.paths();
    let config = match read_run_config(&paths) {
        Ok(config) => config,
        Err(code) => return code,
    };
    let mut health = Health::default();
    report_model_files(&paths, &config, &mut health);
    report_service(&paths, &config, &mut health).await;
    report_logs_and_requests(&paths, &config, &mut health);
    health.conclude()
}

pub(super) async fn verify(opts: UpOptions) -> i32 {
    if opts.quick {
        return verify_quick(&opts).await;
    }
    let paths = opts.dirs.paths();
    let (config, stamp_dir, token) = match verify_inputs(&paths) {
        Ok(inputs) => inputs,
        Err(code) => return code,
    };
    let tier_failed = tier_has_failed(&config, &paths);
    let started = SystemClock.now();
    say(concat!(
        "hashing both shards (and the archive, when it is a file) in full, in parallel; ",
        "this renews the stamps"
    ));
    let engine = run_engine_verification(&paths, &config, token);
    let archive = hash_archive_file(&paths, &config, stamp_dir);
    let (engine, archive) = tokio::join!(engine, archive);
    let mut code = engine_outcome(engine, &paths) | archive_outcome(archive);
    if tier_failed {
        eprintln!(
            "leleka: the expert profile is missing or does not match its pinned digest; rerun `leleka up` (or pass \
            --no-expert-tier to accept the slower decode)"
        );
        code = 1;
    }
    say_verdict(code, started);
    code
}

fn say_verdict(code: i32, started: std::time::Instant) {
    say(&format!(
        "verification {} in {:.1}s",
        if code == 0 { "passed" } else { "FAILED" },
        started.elapsed().as_secs_f32()
    ));
}

/// The configuration, the stamp directory and the token the verification needs, or the exit code of the refusal.
fn verify_inputs(paths: &Paths) -> Result<(RunConfig, PathBuf, String), i32> {
    let config = read_run_config(paths)?;
    let stamp_dir = prepare_stamp_dir(paths)?;
    let token = runtime_token(paths)?;
    Ok((config, stamp_dir, token))
}

/// The expert tier's table is 192 KiB: checked first, loudly, because losing it is a silent large slowdown.
fn tier_has_failed(config: &RunConfig, paths: &Paths) -> bool {
    let tier = crate::expert_profile::tier_report(config, &paths.dirs.assets);
    say(&tier.line());
    !tier.on && !tier.opted_out && config.profile.expert_profile.is_some()
}

fn prepare_stamp_dir(paths: &Paths) -> Result<PathBuf, i32> {
    let stamp_dir = paths.engine_stamps();
    if let Err(error) = std::fs::create_dir_all(&stamp_dir) {
        eprintln!("leleka: cannot create {}: {error}", stamp_dir.display());
        return Err(1);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&stamp_dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(stamp_dir)
}

/// The token the engine needs, from the environment file of the installation.
fn runtime_token(paths: &Paths) -> Result<String, i32> {
    use crate::{config::RUNTIME_TOKEN_ENV, facts::parse_env_file};
    let env = std::fs::read_to_string(paths.env_file())
        .map(|text| parse_env_file(&text))
        .unwrap_or_default();
    env.get(RUNTIME_TOKEN_ENV).cloned().ok_or_else(|| {
        eprintln!(
            "leleka: {} has no {RUNTIME_TOKEN_ENV}; run `leleka up`",
            paths.env_file().display()
        );
        2
    })
}

async fn run_engine_verification(
    paths: &Paths,
    config: &RunConfig,
    token: String,
) -> std::io::Result<std::process::ExitStatus> {
    tokio::process::Command::new(paths.bin("leleka-inference"))
        .args(config.verify_args(true))
        .env(crate::config::RUNTIME_TOKEN_ENV, token)
        .env_remove("HF_TOKEN")
        .stdin(std::process::Stdio::null())
        .status()
        .await
}

fn engine_outcome(engine: std::io::Result<std::process::ExitStatus>, paths: &Paths) -> i32 {
    match engine {
        Ok(status) if status.success() => 0,
        Ok(status) => {
            eprintln!(
                "leleka: the engine's verification failed ({status}); a file does not match its pinned digest"
            );
            1
        }
        Err(error) => {
            eprintln!(
                "leleka: cannot run {}: {error}",
                paths.bin("leleka-inference").display()
            );
            1
        }
    }
}

type ArchiveHash = Result<Result<Option<f64>, String>, tokio::task::JoinError>;

/// A sealed-memfd profile cannot hand the engine the file (it must be read-only and owned); the archive file is
/// hashed here instead, against the pinned digest, and stamped for the supervisor (kind `kar-source`).
async fn hash_archive_file(paths: &Paths, config: &RunConfig, stamp_dir: PathBuf) -> ArchiveHash {
    let kar = paths.kar();
    let memfd = config.profile.kar_source == crate::profile::KarSource::Memfd;
    let stamps = VerifyStamps::new(stamp_dir, true);
    tokio::task::spawn_blocking(move || hash_and_stamp_archive(&kar, memfd, &stamps)).await
}

fn hash_and_stamp_archive(
    kar: &Path,
    memfd: bool,
    stamps: &VerifyStamps,
) -> Result<Option<f64>, String> {
    if !memfd {
        return Ok(None);
    }
    let begun = SystemClock.now();
    let file =
        std::fs::File::open(kar).map_err(|e| format!("cannot open {}: {e}", kar.display()))?;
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

fn archive_outcome(archive: ArchiveHash) -> i32 {
    match archive {
        Ok(Ok(Some(seconds))) => {
            say(&format!(
                "archive file matches the pinned SHA-256 ({seconds:.1}s); stamped"
            ));
            0
        }
        Ok(Ok(None)) => 0,
        Ok(Err(message)) => {
            eprintln!("leleka: {message}");
            1
        }
        Err(error) => {
            eprintln!("leleka: archive verification failed to run: {error}");
            1
        }
    }
}
