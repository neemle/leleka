//! `leleka up` installs the expert profile offline (embedded table) and reports it.

use crate::harness::*;
use leleka_deploy::{
    app::run_up,
    config::RunConfig,
    plan::{FsState, plan_steps},
    profile::Profile,
    steps::gather_fs,
};
use std::fs;

#[tokio::test]
async fn up_installs_the_expert_profile_offline_and_reports_it() {
    use leleka_deploy::expert_profile::{
        FileState, PROFILE_ENV, file_state, sha256_hex, tier_report,
    };
    let fixture = Fixture::new("expert");
    let bin_src = fixture.root.join("release/bin");
    fixture.install_fake_binaries(&bin_src);
    let (cublas, mtp) = (fixture.root.join("cublas"), fixture.root.join("mtp-src"));
    fake_libraries(&cublas);
    mtp_source(&mtp);
    // A profile that pins the digest of a small fixture, so that the flow runs without the real 192 KiB table.
    let table = b"STRP-fixture: a stand-in for the ranked expert table".to_vec();
    let digest = sha256_hex(&table);
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.expert_profile_sha256 = Some(digest.clone());
    let profile_file = fixture.root.join("profile.json");
    fs::write(&profile_file, serde_json::to_string(&profile).unwrap()).unwrap();
    let local = fixture.root.join("table.bin");
    fs::write(&local, &table).unwrap();
    let paths = fixture.dirs.paths();
    let table_path = fixture.dirs.assets.join("data/expert-profile.bin");
    let flags = [
        profile_file.display().to_string(),
        local.display().to_string(),
    ];

    // No table, offline, no override: the plan blocks with both ways out, before anything is downloaded.
    let opts = up_options_with(
        &fixture,
        &bin_src,
        &cublas,
        &mtp,
        &flags[0],
        &["--no-fetch"],
    );
    let ctx = healthy_context(&opts);
    let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
    let step = steps.iter().find(|s| s.id == "expert-profile").unwrap();
    assert_eq!(step.state.tag(), "BLOCKED", "{step:?}");
    assert!(
        step.state.why().contains("--expert-profile-file")
            && step.state.why().contains("--no-expert-tier")
    );

    // With the local copy: installed, verified, configured, reported ON.
    let opts = up_options_with(
        &fixture,
        &bin_src,
        &cublas,
        &mtp,
        &flags[0],
        &["--expert-profile-file", &flags[1]],
    );
    let ctx = healthy_context(&opts);
    let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
    assert_eq!(
        steps
            .iter()
            .find(|s| s.id == "expert-profile")
            .unwrap()
            .state
            .tag(),
        "todo"
    );
    assert_eq!(run_up(&ctx, &steps).await.unwrap(), 0);
    assert_eq!(file_state(&table_path, &digest), FileState::Valid);
    let config = RunConfig::read(&paths.run_config()).unwrap();
    assert_eq!(
        config.engine_env.get(PROFILE_ENV),
        Some(&table_path.display().to_string())
    );
    let report = tier_report(&config, &fixture.dirs.assets);
    assert!(
        report.on && report.line().starts_with("expert tier ON"),
        "{}",
        report.line()
    );

    // Second run: done, nothing rewritten.
    let ctx = healthy_context(&opts);
    let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
    assert_eq!(
        steps
            .iter()
            .find(|s| s.id == "expert-profile")
            .unwrap()
            .state
            .tag(),
        "done"
    );
    assert_eq!(run_up(&ctx, &steps).await.unwrap(), 0);

    // The file changes behind the service's back: the report turns OFF and the start drops the switches.
    fs::write(&table_path, b"corrupted").unwrap();
    let report = tier_report(&config, &fixture.dirs.assets);
    assert!(
        !report.on && report.line().starts_with("WARNING expert tier OFF"),
        "{}",
        report.line()
    );
    let (env, _) = leleka_deploy::expert_profile::start_environment(&config, &fixture.dirs.assets);
    assert!(!env.contains_key(PROFILE_ENV));
    // `up` without an override refuses to guess: the wrong file blocks the plan (it is never silently ignored).
    let opts = up_options_with(&fixture, &bin_src, &cublas, &mtp, &flags[0], &[]);
    let ctx = healthy_context(&opts);
    let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
    assert_eq!(
        steps
            .iter()
            .find(|s| s.id == "expert-profile")
            .unwrap()
            .state
            .tag(),
        "BLOCKED"
    );
    assert!(
        run_up(&ctx, &steps)
            .await
            .unwrap_err()
            .contains("expert-profile")
    );

    // The explicit opt-out is recorded and reported as such.
    let opts = up_options_with(
        &fixture,
        &bin_src,
        &cublas,
        &mtp,
        &flags[0],
        &["--no-expert-tier"],
    );
    let ctx = healthy_context(&opts);
    let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
    assert_eq!(run_up(&ctx, &steps).await.unwrap(), 0);
    let config = RunConfig::read(&paths.run_config()).unwrap();
    assert!(!config.expert_tier && !config.engine_env.contains_key(PROFILE_ENV));
    let report = tier_report(&config, &fixture.dirs.assets);
    assert!(
        !report.on && report.opted_out && report.line().contains("explicit opt-out"),
        "{}",
        report.line()
    );
}

#[tokio::test]
async fn first_start_installs_the_embedded_expert_profile_without_a_network() {
    use leleka_deploy::expert_profile::{
        FileState, PINNED_BYTES, PINNED_SHA256, file_state, tier_report,
    };
    let fixture = Fixture::new("embedded");
    let bin_src = fixture.root.join("release/bin");
    fixture.install_fake_binaries(&bin_src);
    let (cublas, mtp) = (fixture.root.join("cublas"), fixture.root.join("mtp-src"));
    fake_libraries(&cublas);
    mtp_source(&mtp);
    // The real 3080 profile pins the upstream table; no --no-expert-tier, no --expert-profile-file, no network tool on PATH.
    let opts = up_options_with(
        &fixture,
        &bin_src,
        &cublas,
        &mtp,
        "rtx3080-16g",
        &["--no-fetch"],
    );
    let mut ctx = healthy_context(&opts);
    ctx.facts.tools.insert("curl".into(), false);
    ctx.facts.tools.insert("wget".into(), false);
    let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
    let step = steps.iter().find(|s| s.id == "expert-profile").unwrap();
    assert_eq!(step.state.tag(), "todo", "{step:?}");
    assert!(
        step.state.why().contains("embedded in this binary"),
        "{step:?}"
    );
    leleka_deploy::steps::provision_expert_profile(&ctx).unwrap();
    let table = fixture.dirs.assets.join("data/expert-profile.bin");
    assert_eq!(file_state(&table, PINNED_SHA256), FileState::Valid);
    assert_eq!(fs::metadata(&table).unwrap().len(), PINNED_BYTES);
    let config = ctx.config.as_ref().unwrap();
    let report = tier_report(config, &fixture.dirs.assets);
    assert!(
        report.on && report.line().contains("8f59b4aa...388975baf"),
        "{}",
        report.line()
    );
    // Re-planned: nothing left to do.
    let steps = plan_steps(&healthy_context(&opts), &FsState::default());
    assert_eq!(
        steps
            .iter()
            .find(|s| s.id == "expert-profile")
            .unwrap()
            .state
            .tag(),
        "done"
    );
}
