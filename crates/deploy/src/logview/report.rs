//! `leleka report`: host facts, install and service summaries and the report file.

use super::{
    Entry, Filter, Level, Path, PathBuf, ReportArgs, ReportInputs, UpOptions, Value, Write, build_report, collect,
    format_utc_ms, json, now_ms, recent_requests, redact,
};

pub(super) fn host_facts() -> Value {
    let facts = crate::facts::probe(&crate::facts::ProbeRequest::default());
    json!({
        "os": facts.os,
        "arch": facts.arch,
        "wsl": facts.wsl,
        "cpu_cores": facts.cpu_cores,
        "ram_total_mib": facts.memory.total >> 20,
        "ram_available_mib": facts.memory.available >> 20,
        "swap_total_mib": facts.memory.swap_total >> 20,
        "gpus": facts.gpus.iter().map(|g| {
            json!({"name": g.name, "driver": g.driver, "vram_total_mib": g.vram_total_mib, "sm": g.sm})
        }).collect::<Vec<_>>(),
    })
}

/// The settings that explain behaviour, from the run configuration (no paths of the model volume, no ports, no tokens).
pub(super) fn install_summary(config: &crate::config::RunConfig) -> Value {
    json!({
        "leleka_version": config.leleka_version,
        "model_id": config.model_id,
        "model_digest": config.model_digest,
        "profile": config.profile.name,
        "preset": config.preset,
        "kar_source": config.profile.kar_source.as_str(),
        "gpu": config.gpu,
        "expert_tier_enabled": config.expert_tier,
        "logs": {"limit_mib": config.logs.limit_mib, "keep": config.logs.keep},
        "engine_env_keys": config.engine_env.keys().collect::<Vec<_>>(),
    })
}

pub(super) fn service_summary(status: &Value, now_secs: u64) -> Value {
    json!({
        "phase": status["phase"],
        "ready": status["ready"],
        "uptime_s": status["started_unix"].as_u64().map(|s| now_secs.saturating_sub(s)),
        "engine_restarts_total": status["restarts_total"],
        "last_restart_unix": status["last_restart_unix"],
        "last_restart_reason": status["last_restart_reason"],
        "health": status["health"],
        "log_bytes": status["log_bytes"],
        "message": status["message"],
    })
}

/// Register what must never appear in the report: the API key and the internal tokens.
pub(super) fn register_local_secrets(paths: &crate::layout::Paths) {
    if let Ok(key) = std::fs::read_to_string(paths.api_key()) {
        redact::register_secret(key.trim());
    }
    if let Ok(text) = std::fs::read_to_string(paths.env_file()) {
        for (_, value) in crate::facts::parse_env_file(&text) {
            redact::register_secret(&value);
        }
    }
}

pub fn gather_report(opts: &UpOptions, last: usize) -> (ReportInputs, Option<String>) {
    let paths = opts.dirs.paths();
    register_local_secrets(&paths);
    let now = now_ms();
    let config = crate::config::RunConfig::read(&paths.run_config()).ok();
    let expert_tier = config.as_ref().map(expert_tier_value);
    let service = std::fs::read_to_string(paths.status_file())
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .map(|s| service_summary(&s, now / 1000));
    let logs_dir = paths.logs();
    let warnings = recent_warnings(&logs_dir);
    let log_files = list_log_files(&logs_dir);
    let home = home_directory();
    (
        ReportInputs {
            now_ms: now,
            version: crate::app::version_text(),
            config: config.as_ref().map(install_summary),
            expert_tier,
            host: host_facts(),
            service,
            recent: recent_requests(&logs_dir, last),
            warnings,
            log_files,
        },
        home,
    )
}

fn expert_tier_value(c: &crate::config::RunConfig) -> Value {
    serde_json::to_value(crate::expert_profile::tier_report(c, &c.dirs().assets))
        .unwrap_or(Value::Null)
}

/// The home directory, which the report replaces by `~`.
fn home_directory() -> Option<String> {
    crate::env_settings::home_text()
}

/// The newest 50 warning and error entries of the logs.
fn recent_warnings(logs_dir: &Path) -> Vec<Entry> {
    collect(
        logs_dir,
        &Filter {
            min_level: Level::Warn,
            tail: 50,
            ..Filter::default()
        },
    )
}

/// The names and sizes of the files in the log directory, sorted.
fn list_log_files(logs_dir: &Path) -> Vec<(String, u64)> {
    let mut log_files = Vec::new();
    if let Ok(read) = std::fs::read_dir(logs_dir) {
        for item in read.flatten() {
            if let Ok(meta) = item.metadata()
                && meta.is_file()
            {
                log_files.push((item.file_name().to_string_lossy().into_owned(), meta.len()));
            }
        }
    }
    log_files.sort();
    log_files
}

pub fn run_report(opts: &UpOptions, args: &ReportArgs) -> i32 {
    let paths = opts.dirs.paths();
    let (inputs, home) = gather_report(opts, args.last);
    let report = build_report(&inputs, home.as_deref());
    let text = serde_json::to_string_pretty(&report).unwrap_or_default() + "\n";
    let stamp = format_utc_ms(inputs.now_ms)
        .replace([':', '.'], "")
        .replace("T", "-")
        .replace('Z', "");
    let destination = report_destination(args, &paths, &stamp);
    if !args.yes {
        print_preview(args, &inputs, &text, destination.as_deref());
        return 3;
    }
    match destination {
        None => {
            print!("{text}");
            0
        }
        Some(path) => write_and_say(&path, &text),
    }
}

/// Where the report goes: `-` is standard output, a path is a file, and the default is a stamped file in the state
/// directory.
fn report_destination(
    args: &ReportArgs,
    paths: &crate::layout::Paths,
    stamp: &str,
) -> Option<PathBuf> {
    match args.out.as_deref() {
        Some("-") => None,
        Some(path) => Some(PathBuf::from(path)),
        None => Some(
            paths
                .dirs
                .state
                .join("reports")
                .join(format!("leleka-report-{stamp}.json")),
        ),
    }
}

/// What a report would contain, without writing anything (the answer to a `leleka report` without `--yes`).
fn print_preview(args: &ReportArgs, inputs: &ReportInputs, text: &str, destination: Option<&Path>) {
    println!("leleka report: nothing has been written or sent. A report would contain:");
    println!(
        "  build         {} lines (version, commit, Strata pin, target)",
        inputs.version.lines().count()
    );
    println!(
        "  install       profile, preset, model digest, expert tier ON/OFF with the table's digest"
    );
    println!("  host          OS, CPU cores, RAM, GPU names and VRAM");
    println!(
        "  service       phase, uptime, engine restarts and the last restart's reason, health"
    );
    print_record_counts(args, inputs);
    println!(
        "  never         prompts, model output, tool arguments, the API key, tokens, host name"
    );
    println!("  size          {} bytes", text.len());
    match destination {
        Some(path) => println!("  would write   {}", path.display()),
        None => println!("  would write   standard output"),
    }
    println!(
        "The file stays on this machine; you attach it to your feedback yourself. Nothing is ever uploaded by Leleka."
    );
    println!(
        "Run `leleka report --yes` to write it (add --out FILE to choose where, --last N for more request records)."
    );
}

fn print_record_counts(args: &ReportArgs, inputs: &ReportInputs) {
    println!(
        "  requests      statistics and the last {} request records ({} found): ids, token counts, timings, outcome",
        args.last,
        inputs.recent.len()
    );
    println!(
        "  warnings      {} recent warning and error lines of the logs (secrets removed, text clipped)",
        inputs.warnings.len()
    );
}

fn write_and_say(path: &Path, text: &str) -> i32 {
    match write_report(path, text) {
        Ok(()) => {
            println!(
                concat!(
                    "leleka report: wrote {} ({} bytes). Attach that file to your ",
                    "feedback; review it first if you like, it is plain JSON."
                ),
                path.display(),
                text.len()
            );
            0
        }
        Err(error) => {
            eprintln!("leleka: cannot write {}: {error}", path.display());
            1
        }
    }
}

pub(super) fn write_report(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("json.tmp");
    {
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&temp)?
        };
        #[cfg(not(unix))]
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp)?;
        file.write_all(text.as_bytes())?;
        file.flush()?;
    }
    std::fs::rename(&temp, path)
}
