//! The expert-profile step: its place in the plan, its states and the digest that decides a download.

use super::{
    Context, ExpertProfileState, FsState, Mode, Profile, StepState, context, expert_profile_state, expert_step, gather,
    options, plan_steps, state_of,
};

#[test]
fn the_expert_profile_is_planned_before_the_big_downloads() {
    let ctx = context(
        options(&[]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    let ids: Vec<&str> = plan_steps(&ctx, &FsState::default())
        .iter()
        .map(|s| s.id)
        .collect();
    let at = |id: &str| ids.iter().position(|i| *i == id).unwrap();
    assert!(
        at("expert-profile") < at("model")
            && at("expert-profile") < at("kar")
            && at("expert-profile") < at("config"),
        "{ids:?}"
    );
}

#[test]
fn the_expert_profile_step_covers_every_state_and_never_stays_silent() {
    // present with the pinned digest: nothing to do
    assert!(matches!(
        expert_step(&[], ExpertProfileState::Valid),
        StepState::Done(why) if why.contains("8f59b4aa...388975baf")
    ));
    // missing: the table embedded in the binary is installed, with or without network
    for extra in [&[][..], &["--no-fetch"]] {
        let embedded = expert_step(extra, ExpertProfileState::Absent);
        assert!(
            matches!(&embedded, StepState::Todo(why) if why.contains("196632-byte table embedded") && why.contains("no \
                network")),
            "{embedded:?}"
        );
    }
    check_the_offline_route_installs_from_the_local_file();
    check_a_wrong_digest_is_blocked();
    check_a_wrong_digest_is_replaced_on_request();
    check_the_opt_out_is_skipped();
}

fn check_the_offline_route_installs_from_the_local_file() {
    let local = expert_step(
        &[
            "--no-fetch",
            "--expert-profile-file",
            "/mnt/usb/expert-profile.bin",
        ],
        ExpertProfileState::Absent,
    );
    assert!(
        matches!(&local, StepState::Todo(why) if why.contains("/mnt/usb/expert-profile.bin")),
        "{local:?}"
    );
}

fn check_a_wrong_digest_is_blocked() {
    // a file with another digest is never used silently: blocked, or replaced (moved aside) on request
    let wrong = expert_step(&[], ExpertProfileState::WrongDigest);
    assert!(
        matches!(&wrong, StepState::Blocked(why) if why.contains("is not used") && why.contains("Move it aside")),
        "{wrong:?}"
    );
}

fn check_a_wrong_digest_is_replaced_on_request() {
    let replace = expert_step(
        &["--expert-profile-file", "/x/p.bin"],
        ExpertProfileState::WrongDigest,
    );
    assert!(
        matches!(&replace, StepState::Todo(why) if why.contains("moved aside")),
        "{replace:?}"
    );
}

fn check_the_opt_out_is_skipped() {
    // the explicit opt-out is a Skip that says OFF
    let off = expert_step(&["--no-expert-tier"], ExpertProfileState::OptedOut);
    assert!(
        matches!(&off, StepState::Skip(why) if why.contains("OFF")),
        "{off:?}"
    );
}

fn check_another_digest_is_blocked_with_both_ways_out(ctx: &Context) {
    let steps = plan_steps(ctx, &FsState::default());
    assert!(
        matches!(
            state_of(&steps, "expert-profile"),
            StepState::Blocked(why)
                if why.contains("--expert-profile-file") && why.contains("--no-expert-tier")
        ),
        "{:?}",
        state_of(&steps, "expert-profile")
    );
}

#[test]
fn only_a_profile_with_another_digest_needs_a_download_or_a_file() {
    let mut ctx = context(
        options(&[]),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    // no curl or wget: the embedded table does not need them
    ctx.facts.tools.insert("curl".into(), false);
    ctx.needs.expert_profile = Some(ExpertProfileState::Absent);
    let steps = plan_steps(&ctx, &FsState::default());
    assert!(
        matches!(state_of(&steps, "expert-profile"), StepState::Todo(why) if why.contains("embedded in this binary"))
    );
    // a profile that pins another digest has no embedded table and no download source: blocked with both ways out
    ctx.profile.as_mut().unwrap().expert_profile_sha256 = Some("ab".repeat(32));
    check_another_digest_is_blocked_with_both_ways_out(&ctx);
    ctx.opts.expert_profile_file = Some("/x/p.bin".into());
    let steps = plan_steps(&ctx, &FsState::default());
    assert!(matches!(
        state_of(&steps, "expert-profile"),
        StepState::Todo(_)
    ));
}

#[test]
fn the_gathered_environment_names_the_table_unless_the_tier_is_opted_out() {
    let dir = std::env::temp_dir().join(format!("leleka-expert-gather-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gathered = |extra: &[&str]| {
        let mut args = vec!["--profile", "rtx5090-32g"];
        args.extend_from_slice(extra);
        let mut opts = options(&args);
        opts.dirs.assets = dir.clone();
        gather(&opts, crate::env_settings::nothing)
    };
    // The table is absent: the configuration still names it (the step provisions it before the configuration is
    // written).
    let with_tier = gathered(&[]);
    let config = with_tier.config.as_ref().unwrap();
    assert!(
        config.expert_tier
            && config
                .engine_env
                .contains_key(crate::expert_profile::PROFILE_ENV)
    );
    assert_eq!(
        with_tier.needs.expert_profile,
        Some(ExpertProfileState::Absent)
    );
    check_the_opt_out_is_recorded(&gathered(&["--no-expert-tier"]));
    let _ = std::fs::remove_dir_all(dir);
}

fn check_the_opt_out_is_recorded(without: &Context) {
    // The opt-out leaves the switches out and is recorded, so `status` can say "explicit opt-out".
    let config = without.config.as_ref().unwrap();
    assert!(
        !config.expert_tier
            && !config
                .engine_env
                .contains_key(crate::expert_profile::PROFILE_ENV)
    );
    assert_eq!(
        without.needs.expert_profile,
        Some(ExpertProfileState::OptedOut)
    );
}

#[test]
fn expert_profile_needs_the_pinned_digest() {
    let dir = std::env::temp_dir().join(format!("leleka-expert-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("data")).unwrap();
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    assert_eq!(
        expert_profile_state(&profile, &dir),
        Some(ExpertProfileState::Absent)
    );
    std::fs::write(dir.join("data/expert-profile.bin"), b"not the profile").unwrap();
    assert_eq!(
        expert_profile_state(&profile, &dir),
        Some(ExpertProfileState::WrongDigest)
    );
    // the server profile names the same shipped routing profile (default digest)
    assert_eq!(
        expert_profile_state(&Profile::builtin("rtx5090-32g").unwrap(), &dir),
        Some(ExpertProfileState::WrongDigest)
    );
    std::fs::remove_dir_all(dir).unwrap();
}
