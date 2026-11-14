//! Which steps a fresh, finished, blocked or re-verified deployment plans, and with what command.

use super::{
    Context, ExpertProfileState, FsState, Mode, Step, StepState, UnitScopeTag, context, options, plan_steps,
    render_plan, state_of,
};

/// The steps a fresh server plans: every one of them but the preflight.
const EVERY_STEP: [&str; 11] = [
    "layout",
    "binaries",
    "expert-profile",
    "secrets",
    "model",
    "kar",
    "tokenizer",
    "config",
    "service",
    "start",
    "ready",
];

/// A deployment in which everything is in place and the service answers.
fn finished_fs() -> FsState {
    FsState {
        dirs_exist: true,
        binaries_current: true,
        binaries_source_ok: true,
        cublas_ready: true,
        secrets_present: true,
        shards_stamp_ok: true,
        kar_stamp_ok: true,
        kar_present: true,
        mtp_present: true,
        tokenizer_present: true,
        configs_current: true,
        unit_current: true,
        service_ready: true,
    }
}

#[test]
fn fresh_server_plans_every_step() {
    let mut ctx = context(
        options(&[]),
        Mode::Systemd(UnitScopeTag::System),
        "NVIDIA GeForce RTX 5090",
        120,
    );
    ctx.needs.expert_profile = Some(ExpertProfileState::Absent);
    let steps = plan_steps(
        &ctx,
        &FsState {
            binaries_source_ok: true,
            mtp_present: true,
            ..FsState::default()
        },
    );
    for id in EVERY_STEP {
        assert!(
            matches!(state_of(&steps, id), StepState::Todo(_)),
            "{id}: {:?}",
            state_of(&steps, id)
        );
    }
    check_the_plan_text_names_the_derivation(&ctx, &steps);
}

fn check_the_plan_text_names_the_derivation(ctx: &Context, steps: &[Step]) {
    let text = render_plan(ctx, steps).replace('\\', "/");
    let derive = concat!(
        "model ensure-sharded-streamed qwen-iq3-s --source-dir /data/leleka/model ",
        "--output /data/leleka/qwen-iq3-s-l2-v4.kar --levels 2"
    );
    assert!(text.contains(derive), "{text}");
    assert!(text.contains("--kar-archive-fd {FD}"), "{text}");
}

#[test]
fn finished_deployment_is_done_except_nothing_to_do() {
    let ctx = context(
        options(&[]),
        Mode::Systemd(UnitScopeTag::System),
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let steps = plan_steps(&ctx, &finished_fs());
    for step in &steps {
        if step.id != "preflight" {
            assert!(
                matches!(step.state, StepState::Done(_)),
                "{} is {:?}",
                step.id,
                step.state
            );
        }
    }
    // The plan of a finished deployment prints no commands (nothing will run).
    assert!(!render_plan(&ctx, &steps[1..]).contains("$ "));
}

#[test]
fn missing_pieces_block_with_the_reason() {
    let ctx = context(
        options(&["--no-fetch", "--no-install-cublas"]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let steps = plan_steps(&ctx, &FsState::default());
    assert!(matches!(
        state_of(&steps, "binaries"),
        StepState::Blocked(_)
    ));
    assert!(matches!(state_of(&steps, "cublas"), StepState::Blocked(_)));
    assert!(matches!(state_of(&steps, "model"), StepState::Blocked(_)));
    assert!(matches!(state_of(&steps, "kar"), StepState::Blocked(_)));
    let mtp = state_of(&steps, "mtp-pack");
    assert!(
        matches!(mtp, StepState::Blocked(_)) && mtp.why().contains("no automated producer"),
        "{mtp:?}"
    );
    assert!(matches!(state_of(&steps, "service"), StepState::Skip(_)));
}

#[test]
fn the_archive_step_covers_the_shards_and_trust_archive_does_not() {
    let ctx = context(
        options(&[]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let steps = plan_steps(
        &ctx,
        &FsState {
            binaries_source_ok: true,
            ..FsState::default()
        },
    );
    assert!(
        state_of(&steps, "model")
            .why()
            .contains("inside the archive step")
    );
    check_trusting_needs_an_archive_to_trust();
}

fn check_trusting_needs_an_archive_to_trust() {
    let trusted = context(
        options(&["--trust-archive"]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let steps = plan_steps(
        &trusted,
        &FsState {
            binaries_source_ok: true,
            kar_present: true,
            ..FsState::default()
        },
    );
    assert!(
        !state_of(&steps, "model")
            .why()
            .contains("inside the archive step")
    );
    assert!(state_of(&steps, "kar").why().contains("--trust-archive"));
    check_trusting_without_an_archive_trusts_nothing(&trusted);
}

fn check_trusting_without_an_archive_trusts_nothing(trusted: &Context) {
    // Trusting needs an archive to trust.
    let steps = plan_steps(
        trusted,
        &FsState {
            binaries_source_ok: true,
            ..FsState::default()
        },
    );
    assert!(!state_of(&steps, "kar").why().contains("--trust-archive"));
}

#[test]
fn mtp_pack_import_is_a_todo_when_given() {
    let ctx = context(
        options(&["--mtp-pack", "/tmp/mtp-rt.tar.gz"]),
        Mode::None,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let steps = plan_steps(
        &ctx,
        &FsState {
            binaries_source_ok: true,
            ..FsState::default()
        },
    );
    assert!(matches!(state_of(&steps, "mtp-pack"), StepState::Todo(_)));
    assert!(matches!(state_of(&steps, "start"), StepState::Skip(_)));
}

#[test]
fn reverify_replans_verified_assets() {
    let ctx = context(
        options(&["--reverify"]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let steps = plan_steps(
        &ctx,
        &FsState {
            shards_stamp_ok: true,
            kar_stamp_ok: true,
            binaries_source_ok: true,
            ..FsState::default()
        },
    );
    assert!(
        matches!(state_of(&steps, "model"), StepState::Todo(_))
            && matches!(state_of(&steps, "kar"), StepState::Todo(_))
    );
}

#[test]
fn laptop_plan_uses_the_file_engine_command() {
    let ctx = context(
        options(&[]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 3080 Laptop GPU",
        86,
    );
    let steps = plan_steps(&ctx, &FsState::default());
    let text = render_plan(&ctx, &steps).replace('\\', "/");
    assert!(
        text.contains("--kar-archive-file /data/leleka/qwen-iq3-s-l2-v4.kar")
            && text.contains("--context-tokens 262144"),
        "{text}"
    );
    assert!(text.contains("rtx3080-16g"));
}
