//! Preparing and re-planning the steps of `up`.

use leleka_obs::time::{Clock as _, SystemClock};
use super::{
    Changes, Context, RunConfig, Step, StepState, ensure_kar, extract_tokenizer, fetch_and_verify_model,
    gather_fs, import_mtp_pack, init_api_key, install_binaries, install_cublas, kar_runs_tool, make_dirs, plan_steps,
    provision_expert_profile, say, write_configs, write_secrets_and_env,
};

pub async fn prepare(ctx: &Context, steps: &[Step]) -> Result<Changes, String> {
    let mut changes = Changes::default();
    let total = steps.len();
    for (index, step) in steps.iter().enumerate() {
        if !step_runs(ctx, steps, step)? {
            continue;
        }
        say(&format!("[{}/{}] {}", index + 1, total, step.title));
        let started = SystemClock.now();
        let result: Result<(), String> = if step.id == "secrets" {
            prepare_secrets(ctx).await?
        } else {
            run_step(ctx, step.id, &mut changes).await
        };
        result.map_err(|e| format!("step {} failed: {e}", step.id))?;
        say(&format!(
            "[{}/{}] done in {:.1}s",
            index + 1,
            total,
            started.elapsed().as_secs_f32()
        ));
    }
    Ok(changes)
}

/// Does `prepare` execute this step? A blocked step ends the run; done, skipped and later steps are not executed here.
fn step_runs(ctx: &Context, steps: &[Step], step: &Step) -> Result<bool, String> {
    match &step.state {
        StepState::Blocked(why) => {
            return Err(format!(
                "step {} ({}) is blocked: {why}",
                step.id, step.title
            ));
        }
        StepState::Done(_) | StepState::Skip(_) => return Ok(false),
        StepState::Todo(_) => {}
    }
    if matches!(step.id, "preflight" | "service" | "start" | "ready") {
        return Ok(false);
    }
    if step.id == "model" && kar_runs_tool(ctx, steps) {
        say("the shards are fetched and verified by the archive step below");
        return Ok(false);
    }
    Ok(true)
}

/// The secrets file is written first; its failure ends the run as it is, the API key follows as an ordinary step
/// result.
async fn prepare_secrets(ctx: &Context) -> Result<Result<(), String>, String> {
    write_secrets_and_env(ctx)?;
    Ok(init_api_key(ctx).await)
}

async fn run_step(ctx: &Context, id: &str, changes: &mut Changes) -> Result<(), String> {
    match id {
        "model" | "kar" | "mtp-pack" | "tokenizer" => run_model_step(ctx, id).await,
        _ => run_host_step(ctx, id, changes).await,
    }
}

async fn run_host_step(ctx: &Context, id: &str, changes: &mut Changes) -> Result<(), String> {
    match id {
        "layout" => make_dirs(ctx),
        "binaries" => install_binaries(ctx).map(|n| {
            changes.binaries += n;
            say(&format!(
                "installed {n} binaries into {}",
                ctx.paths.bin_dir().display()
            ))
        }),
        "expert-profile" => provision_expert_profile(ctx),
        "cublas" => install_cublas(ctx).await,
        "config" => write_configs(ctx).map(|n| {
            changes.configs += n;
            say(&format!(
                "wrote {n} configuration file(s) in {}",
                ctx.paths.dirs.state.display()
            ))
        }),
        other => Err(format!("internal error: no executor for step {other}")),
    }
}

async fn run_model_step(ctx: &Context, id: &str) -> Result<(), String> {
    match id {
        "model" => fetch_and_verify_model(ctx).await,
        "kar" => ensure_kar(ctx).await,
        "mtp-pack" => import_mtp_pack(ctx).await,
        _ => extract_tokenizer(ctx).await,
    }
}

/// Re-plan with the current state of the disk (after `prepare`), used to decide what `start` has to do.
pub async fn replan(ctx: &Context) -> Vec<Step> {
    let fs = gather_fs(ctx).await;
    plan_steps(ctx, &fs)
}

pub fn config_of(ctx: &Context) -> Result<&RunConfig, String> {
    ctx.config
        .as_ref()
        .ok_or_else(|| "no profile could be selected".to_owned())
}
