//! The plan steps that run the service: the unit, the start and the readiness wait.

use super::{Context, FsState, Mode, Step, StepState, UnitScopeTag, step};

/// The `service` and `start` steps of the chosen mode.
pub(super) fn service_steps(ctx: &Context, fs: &FsState) -> [Step; 2] {
    match ctx.mode {
        Mode::Systemd(scope) => [
            unit_step(ctx, fs, scope),
            systemd_start_step(ctx, fs, scope),
        ],
        Mode::Foreground => [
            skipped_unit_step("foreground mode"),
            foreground_start_step(ctx, fs),
        ],
        Mode::None => [
            skipped_unit_step("--mode none"),
            step(
                "start",
                "start the service",
                StepState::Skip("--mode none".into()),
                vec![],
            ),
        ],
    }
}

fn skipped_unit_step(why: &str) -> Step {
    step(
        "service",
        "systemd unit",
        StepState::Skip(why.into()),
        vec![],
    )
}

/// `--user ` for a user unit, nothing for a system unit.
fn user_flag(scope: UnitScopeTag) -> &'static str {
    if scope == UnitScopeTag::User {
        "--user "
    } else {
        ""
    }
}

fn unit_step(ctx: &Context, fs: &FsState, scope: UnitScopeTag) -> Step {
    let state = if fs.unit_current {
        StepState::Done("installed and enabled".into())
    } else {
        let which = if scope == UnitScopeTag::System {
            "system"
        } else {
            "user"
        };
        StepState::Todo(format!("write {which} unit, daemon-reload, enable"))
    };
    step(
        "service",
        "systemd unit",
        state,
        vec![format!(
            "systemctl {}enable {}",
            user_flag(scope),
            ctx.paths.unit_name()
        )],
    )
}

fn systemd_start_step(ctx: &Context, fs: &FsState, scope: UnitScopeTag) -> Step {
    let state = if fs.service_ready {
        StepState::Done("already ready".into())
    } else {
        StepState::Todo(
            "systemctl start (first start copies the archive and loads the model)".into(),
        )
    };
    step(
        "start",
        "start the service",
        state,
        vec![format!(
            "systemctl {}start {}",
            user_flag(scope),
            ctx.paths.unit_name()
        )],
    )
}

fn foreground_start_step(ctx: &Context, fs: &FsState) -> Step {
    let state = if fs.service_ready {
        StepState::Done("a supervisor is already ready".into())
    } else {
        StepState::Todo("leleka run (Ctrl-C drains and stops)".into())
    };
    step(
        "start",
        "run the supervisor in this terminal",
        state,
        vec![format!(
            "{} run --config {}",
            ctx.paths.bin("leleka").display(),
            ctx.paths.run_config().display()
        )],
    )
}

pub(super) fn ready_step(ctx: &Context, fs: &FsState) -> Step {
    let opts = &ctx.opts;
    let state = if matches!(ctx.mode, Mode::None) {
        StepState::Skip("--mode none".into())
    } else if fs.service_ready {
        StepState::Done("ready".into())
    } else {
        StepState::Todo(format!(
            "poll {} /ready for up to {} s",
            opts.ports.api, opts.timeout_s
        ))
    };
    step(
        "ready",
        "wait for readiness",
        state,
        vec![format!("GET http://{}/ready", opts.ports.api)],
    )
}
