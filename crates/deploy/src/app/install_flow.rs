//! `leleka up`: run the plan, then print or serialize the summary of the installed service.

use super::{
    Context, Mode, Step, StepState, UnitScopeTag, UpOptions, Value, gather, gather_fs, json, json_plan,
    plan_steps, print_report, render_plan, say, steps, supervisor,
};

pub async fn up(opts: UpOptions) -> i32 {
    let ctx = gather(&opts, crate::env_settings::lookup);
    if let Err(message) = &ctx.profile {
        eprintln!("leleka: {message}");
        return 1;
    }
    let report = ctx
        .report
        .as_ref()
        .expect("report exists when the profile does");
    print_report(report);
    if let Some(resources) = &ctx.needs.resources {
        eprint!("{}", resources.render(&ctx.facts));
    }
    let fs = gather_fs(&ctx).await;
    let steps = plan_steps(&ctx, &fs);
    let blocked = has_blocked_step(&steps);
    if opts.dry_run {
        print_dry_run(&ctx, &steps);
        return i32::from(report.failed() || blocked);
    }
    if report.failed() {
        eprintln!(
            "leleka: preflight failed; nothing was changed. Fix the FAIL lines above and rerun the same command."
        );
        return 1;
    }
    eprint!("{}", render_plan(&ctx, &steps));
    finish_up(run_up(&ctx, &steps).await)
}

/// A step other than the preflight that cannot run.
fn has_blocked_step(steps: &[Step]) -> bool {
    steps
        .iter()
        .any(|s| matches!(s.state, StepState::Blocked(_)) && s.id != "preflight")
}

fn finish_up(result: Result<i32, String>) -> i32 {
    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("leleka: {message}");
            eprintln!(
                "leleka: the run is resumable: fix the cause and rerun the same command (finished steps are skipped)."
            );
            1
        }
    }
}

fn print_dry_run(ctx: &Context, steps: &[Step]) {
    if ctx.opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json_plan(ctx, steps)).expect("serializable")
        );
    } else {
        print!("{}", render_plan(ctx, steps));
        println!(
            "mode: {}; nothing was changed (--dry-run)",
            ctx.mode.label()
        );
    }
}

pub async fn run_up(ctx: &Context, steps: &[Step]) -> Result<i32, String> {
    let changes = steps::prepare(ctx, steps).await?;
    let config = steps::config_of(ctx)?;
    match ctx.mode {
        Mode::None => {
            say(&format!(
                "prepared. Start it with: {} run --config {}",
                ctx.paths.bin("leleka").display(),
                ctx.paths.run_config().display()
            ));
            Ok(0)
        }
        Mode::Systemd(scope) => run_systemd(ctx, scope, config, changes.needs_restart()).await,
        Mode::Foreground => run_foreground(ctx, config).await,
    }
}

/// Install the unit, start it (again when something changed) and wait until it answers.
async fn run_systemd(
    ctx: &Context,
    scope: UnitScopeTag,
    config: &crate::config::RunConfig,
    restart_needed: bool,
) -> Result<i32, String> {
    #[cfg(unix)]
    if scope == UnitScopeTag::System {
        steps::ensure_service_user(ctx).await?;
        steps::hand_over_to_service_user(ctx)?;
    }
    let changed = steps::install_unit(ctx, scope).await?;
    steps::start_unit(ctx, scope, changed || restart_needed).await?;
    steps::wait_ready(ctx, Some(scope)).await?;
    summary(ctx, config);
    Ok(0)
}

/// Run the supervisor in this process; the summary is printed as soon as the service answers.
async fn run_foreground(ctx: &Context, config: &crate::config::RunConfig) -> Result<i32, String> {
    check_inherited_descriptor(ctx, config)?;
    if steps::probe_ready(ctx).await {
        say("a supervisor for this state directory is already ready");
        summary(ctx, config);
        return Ok(0);
    }
    if crate::plan::service_running(&ctx.paths) {
        return Err(format!(
            "another supervisor is running for {} (not ready yet); wait for it or stop it first",
            ctx.opts.dirs.state.display()
        ));
    }
    Ok(serve_until_exit(ctx, config).await)
}

/// The supervisor runs here; its exit code ends the call, and the summary is printed once the service answers.
async fn serve_until_exit(ctx: &Context, config: &crate::config::RunConfig) -> i32 {
    let options = supervisor::Options {
        config: ctx.paths.run_config(),
        kar_fd: ctx.opts.kar_fd,
    };
    let run = supervisor::run(options);
    tokio::pin!(run);
    let mut printed = false;
    loop {
        tokio::select! {
            code = &mut run => return code,
            ready = steps::wait_ready(ctx, None), if !printed => {
                printed = true;
                match ready {
                    Ok(()) => summary(ctx, config),
                    Err(message) => say(&message),
                }
            }
        }
    }
}

/// A descriptor passed with `--kar-fd` must suit the profile and be what the engine accepts.
fn check_inherited_descriptor(
    ctx: &Context,
    config: &crate::config::RunConfig,
) -> Result<(), String> {
    let Some(fd) = ctx.opts.kar_fd else {
        return Ok(());
    };
    if config.profile.kar_source == crate::profile::KarSource::None {
        return Err(format!(
            "--kar-fd {fd} was given but profile {} has kar_source none (no archive is used); drop --kar-fd",
            config.profile.name
        ));
    }
    crate::sealed::check_inherited_archive(fd, crate::profile::ARCHIVE_BYTES)
}

pub fn summary_json(ctx: &Context, config: &crate::config::RunConfig) -> Value {
    let gpu = ctx.facts.gpus.iter().find(|g| g.index == ctx.opts.gpu);
    json!({
        "ready": true,
        "endpoint": format!("http://{}", ctx.opts.ports.api),
        "model": config.model_id,
        "model_digest": config.model_digest,
        "api_key_file": ctx.paths.api_key().display().to_string(),
        "gpu": gpu.map(|g| {
            json!({
                "index": g.index, "name": g.name, "sm": g.sm,
                "vram_total_mib": g.vram_total_mib, "driver": g.driver
            })
        }),
        "profile": config.profile.name,
        "gpu_budget_bytes": config.profile.gpu_budget_bytes,
        "context_tokens": config.profile.context_tokens,
        "kar_source": config.profile.kar_source.as_str(),
        "ram_total_bytes": ctx.facts.memory.total,
        "ram_available_at_start_bytes": ctx.facts.memory.available,
        "service": ctx.mode.label(),
        "expert_tier": crate::expert_profile::tier_report(config, &ctx.opts.dirs.assets),
        "logs": ctx.paths.logs().display().to_string(),
        "state": ctx.opts.dirs.state.display().to_string(),
        "assets": ctx.opts.dirs.assets.display().to_string(),
    })
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

pub fn summary(ctx: &Context, config: &crate::config::RunConfig) {
    if ctx.opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary_json(ctx, config)).expect("serializable")
        );
        return;
    }
    let key_file = ctx.paths.api_key().display().to_string();
    let mut text = String::from("\nLeleka is ready.\n");
    text.push_str(&endpoint_lines(ctx, config, &key_file));
    text.push_str(&profile_line(config));
    text.push_str(&host_lines(ctx, config));
    text.push_str(&try_line(ctx, config, &key_file));
    eprintln!("{text}");
}

fn endpoint_lines(ctx: &Context, config: &crate::config::RunConfig, key_file: &str) -> String {
    let gpu = ctx.facts.gpus.iter().find(|g| g.index == ctx.opts.gpu);
    let mut text = format!(
        "  endpoint   http://{}   (loopback only; reach it from elsewhere through an SSH tunnel)\n",
        ctx.opts.ports.api
    );
    text.push_str(&format!(
        "  model      {}  {}\n",
        config.model_id, config.model_digest
    ));
    text.push_str(&format!(
        "  api key    in {key_file}  (send it as `Authorization: Bearer ...`)\n"
    ));
    if let Some(gpu) = gpu {
        text.push_str(&format!(
            "  gpu        {} (GPU {}, sm_{}, {} MiB, driver {})\n",
            gpu.name,
            gpu.index,
            gpu.sm.map_or("?".into(), |s| s.to_string()),
            gpu.vram_total_mib,
            gpu.driver
        ));
    }
    text
}

fn profile_line(config: &crate::config::RunConfig) -> String {
    format!(
        "  profile    {}: VRAM budget {}, context {} tokens, KAR archive as {}\n",
        config.profile.name,
        gib(config.profile.gpu_budget_bytes),
        config.profile.context_tokens,
        archive_form(config)
    )
}

/// How the profile holds the KAR archive, in words.
fn archive_form(config: &crate::config::RunConfig) -> String {
    match config.profile.kar_source {
        crate::profile::KarSource::Memfd => format!(
            "a sealed memfd ({} of RAM held for the life of the service{})",
            gib(config.profile.memfd_bytes()),
            if config.profile.memfd_extents == crate::profile::MemfdExtents::PleOnly {
                "; sparse copy: only the byte ranges the serve path reads, holes elsewhere"
            } else {
                ""
            }
        ),
        crate::profile::KarSource::File => "a read-only file (page cache only)".to_owned(),
        crate::profile::KarSource::None => concat!(
            "none (EXPERIMENTAL: no archive; the PLE rows are read from the GGUF ",
            "shard, qwen4exp-native-mtp-v1)"
        )
        .to_owned(),
    }
}

fn host_lines(ctx: &Context, config: &crate::config::RunConfig) -> String {
    let mut text = format!(
        "  host RAM   {} total, {} available before start\n",
        gib(ctx.facts.memory.total),
        gib(ctx.facts.memory.available)
    );
    text.push_str(&format!(
        "  expert     {}\n",
        crate::expert_profile::tier_report(config, &ctx.opts.dirs.assets).line()
    ));
    text.push_str(&format!("  service    {}\n", ctx.mode.label()));
    if ctx.mode == Mode::Systemd(UnitScopeTag::User) {
        text.push_str(concat!(
            "             a user unit runs while you have a session; `loginctl ",
            "enable-linger $USER` starts it at boot\n"
        ));
    }
    text.push_str(&format!(
        "  logs       {}  (leleka.log, engine.log, gateway.log, api.log)\n",
        ctx.paths.logs().display()
    ));
    text
}

/// The command that sends one request: PowerShell on Windows, `curl` elsewhere.
fn try_line(ctx: &Context, config: &crate::config::RunConfig, key_file: &str) -> String {
    if ctx.facts.os == "windows" {
        return format!(
            "  try        {}\n",
            powershell_try(key_file, &ctx.opts.ports.api, &config.model_id)
        );
    }
    format!(
        "  try        curl -s -H \"Authorization: Bearer $(cat {key_file})\" -H 'content-type: application/json' \
        \\\n               -d '{{\"model\":\"{}\",\"input\":\"hello\",\"max_output_tokens\":32}}' \
        http://{}/v1/responses\n",
        config.model_id, ctx.opts.ports.api
    )
}

/// A PowerShell one-liner that sends one request to the API (the key file may be a UNC path into WSL).
pub fn powershell_try(key_file: &str, api: &str, model: &str) -> String {
    format!(
        "$k=(Get-Content -Raw '{key_file}').Trim(); Invoke-RestMethod -Method Post -Uri http://{api}/v1/responses \
        -Headers @{{Authorization=\"Bearer $k\"}} -ContentType 'application/json' -Body \
        '{{\"model\":\"{model}\",\"input\":\"hello\",\"max_output_tokens\":32}}'"
    )
}
