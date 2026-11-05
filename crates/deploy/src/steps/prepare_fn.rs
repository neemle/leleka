//! Moved out of the parent module by STRA-338: fn prepare, fn replan, fn config_of.

#[allow(unused_imports)]
use super::*;

pub async fn prepare(ctx: &Context, steps: &[Step]) -> Result<Changes, String> {
    let mut changes = Changes::default();
    let total = steps.len();
    for (index, step) in steps.iter().enumerate() {
        match &step.state {
            StepState::Blocked(why) => {
                return Err(format!(
                    "step {} ({}) is blocked: {why}",
                    step.id, step.title
                ));
            }
            StepState::Done(_) | StepState::Skip(_) => continue,
            StepState::Todo(_) => {}
        }
        if matches!(step.id, "preflight" | "service" | "start" | "ready") {
            continue;
        }
        if step.id == "model" && kar_runs_tool(ctx, steps) {
            say("the shards are fetched and verified by the archive step below");
            continue;
        }
        say(&format!("[{}/{}] {}", index + 1, total, step.title));
        let started = Instant::now();
        let result: Result<(), String> = match step.id {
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
            "secrets" => {
                write_secrets_and_env(ctx)?;
                init_api_key(ctx).await
            }
            "model" => fetch_and_verify_model(ctx).await,
            "kar" => ensure_kar(ctx).await,
            "mtp-pack" => import_mtp_pack(ctx).await,
            "tokenizer" => extract_tokenizer(ctx).await,
            "config" => write_configs(ctx).map(|n| {
                changes.configs += n;
                say(&format!(
                    "wrote {n} configuration file(s) in {}",
                    ctx.paths.dirs.state.display()
                ))
            }),
            other => Err(format!("internal error: no executor for step {other}")),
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
