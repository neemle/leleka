//! `leleka up` installs the expert profile offline (embedded table) and reports it.

use crate::harness::*;
use leleka_deploy::{
    app::run_up,
    config::RunConfig,
    plan::{Context, FsState, Step, plan_steps},
    profile::Profile,
    steps::gather_fs,
};
use std::fs;

#[tokio::test]
async fn up_installs_the_expert_profile_offline_and_reports_it() {
    let scene = Scene::new();
    scene.no_table_blocks_with_both_ways_out().await;
    scene.local_copy_is_installed_and_reported_on().await;
    scene.second_run_rewrites_nothing().await;
    scene.a_changed_file_turns_the_report_off().await;
    scene.the_opt_out_is_recorded_and_reported().await;
}

/// The offline scenario: a profile that pins the digest of a small fixture, so that the flow runs without the real
/// table.
struct Scene {
    fixture: Fixture,
    bin_src: std::path::PathBuf,
    cublas: std::path::PathBuf,
    mtp: std::path::PathBuf,
    profile_file: String,
    local: String,
    digest: String,
    table_path: std::path::PathBuf,
}

impl Scene {
    fn new() -> Scene {
        use leleka_deploy::expert_profile::sha256_hex;
        let fixture = Fixture::new("expert");
        let bin_src = fixture.root.join("release/bin");
        fixture.install_fake_binaries(&bin_src);
        let (cublas, mtp) = (fixture.root.join("cublas"), fixture.root.join("mtp-src"));
        fake_libraries(&cublas);
        mtp_source(&mtp);
        let table = b"STRP-fixture: a stand-in for the ranked expert table".to_vec();
        let digest = sha256_hex(&table);
        let mut profile = Profile::builtin("rtx3080-16g").unwrap();
        profile.expert_profile_sha256 = Some(digest.clone());
        let profile_file = fixture.root.join("profile.json");
        fs::write(&profile_file, serde_json::to_string(&profile).unwrap()).unwrap();
        let local = fixture.root.join("table.bin");
        fs::write(&local, &table).unwrap();
        let table_path = fixture.dirs.assets.join("data/expert-profile.bin");
        Scene {
            profile_file: profile_file.display().to_string(),
            local: local.display().to_string(),
            fixture,
            bin_src,
            cublas,
            mtp,
            digest,
            table_path,
        }
    }

    /// The plan of an `up` with these extra flags.
    async fn plan(&self, extra: &[&str]) -> (Context, Vec<Step>) {
        let sources = UpSources {
            bin_src: &self.bin_src,
            cublas: &self.cublas,
            mtp: &self.mtp,
        };
        let opts = up_options_with(&self.fixture, sources, &self.profile_file, extra);
        let ctx = healthy_context(&opts);
        let steps = plan_steps(&ctx, &gather_fs(&ctx).await);
        (ctx, steps)
    }

    /// No table, offline, no override: the plan blocks with both ways out, before anything is downloaded.
    async fn no_table_blocks_with_both_ways_out(&self) {
        let (_, steps) = self.plan(&["--no-fetch"]).await;
        let step = steps.iter().find(|s| s.id == "expert-profile").unwrap();
        assert_eq!(step.state.tag(), "BLOCKED", "{step:?}");
        assert!(
            step.state.why().contains("--expert-profile-file")
                && step.state.why().contains("--no-expert-tier")
        );
    }

    /// With the local copy: installed, verified, configured, reported ON.
    async fn local_copy_is_installed_and_reported_on(&self) {
        use leleka_deploy::expert_profile::{FileState, PROFILE_ENV, file_state, tier_report};
        let (ctx, steps) = self.plan(&["--expert-profile-file", &self.local]).await;
        assert_eq!(expert_step_tag(&steps), "todo");
        assert_eq!(run_up(&ctx, &steps).await.unwrap(), 0);
        assert_eq!(file_state(&self.table_path, &self.digest), FileState::Valid);
        let config = RunConfig::read(&self.fixture.dirs.paths().run_config()).unwrap();
        assert_eq!(
            config.engine_env.get(PROFILE_ENV),
            Some(&self.table_path.display().to_string())
        );
        let report = tier_report(&config, &self.fixture.dirs.assets);
        assert!(
            report.on && report.line().starts_with("expert tier ON"),
            "{}",
            report.line()
        );
    }

    /// Second run: done, nothing rewritten.
    async fn second_run_rewrites_nothing(&self) {
        let (ctx, steps) = self.plan(&["--expert-profile-file", &self.local]).await;
        assert_eq!(expert_step_tag(&steps), "done");
        assert_eq!(run_up(&ctx, &steps).await.unwrap(), 0);
    }

    /// The file changes behind the service's back: the report turns OFF and the start drops the switches.
    async fn a_changed_file_turns_the_report_off(&self) {
        use leleka_deploy::expert_profile::{PROFILE_ENV, start_environment, tier_report};
        let assets = &self.fixture.dirs.assets;
        let config = RunConfig::read(&self.fixture.dirs.paths().run_config()).unwrap();
        fs::write(&self.table_path, b"corrupted").unwrap();
        let report = tier_report(&config, assets);
        assert!(
            !report.on && report.line().starts_with("WARNING expert tier OFF"),
            "{}",
            report.line()
        );
        let (env, _) = start_environment(&config, assets);
        assert!(!env.contains_key(PROFILE_ENV));
        // `up` without an override refuses to guess: the wrong file blocks the plan (it is never silently ignored).
        let (ctx, steps) = self.plan(&[]).await;
        assert_eq!(expert_step_tag(&steps), "BLOCKED");
        assert!(
            run_up(&ctx, &steps)
                .await
                .unwrap_err()
                .contains("expert-profile")
        );
    }

    /// The explicit opt-out is recorded and reported as such.
    async fn the_opt_out_is_recorded_and_reported(&self) {
        use leleka_deploy::expert_profile::{PROFILE_ENV, tier_report};
        let (ctx, steps) = self.plan(&["--no-expert-tier"]).await;
        assert_eq!(run_up(&ctx, &steps).await.unwrap(), 0);
        let config = RunConfig::read(&self.fixture.dirs.paths().run_config()).unwrap();
        assert!(!config.expert_tier && !config.engine_env.contains_key(PROFILE_ENV));
        let report = tier_report(&config, &self.fixture.dirs.assets);
        assert!(
            !report.on && report.opted_out && report.line().contains("explicit opt-out"),
            "{}",
            report.line()
        );
    }
}

/// The state tag of the `expert-profile` step.
fn expert_step_tag(steps: &[Step]) -> &str {
    steps
        .iter()
        .find(|s| s.id == "expert-profile")
        .unwrap()
        .state
        .tag()
}

#[tokio::test]
async fn first_start_installs_the_embedded_expert_profile_without_a_network() {
    let fixture = Fixture::new("embedded");
    let bin_src = fixture.root.join("release/bin");
    fixture.install_fake_binaries(&bin_src);
    let (cublas, mtp) = (fixture.root.join("cublas"), fixture.root.join("mtp-src"));
    fake_libraries(&cublas);
    mtp_source(&mtp);
    // The real 3080 profile pins the upstream table; no --no-expert-tier, no --expert-profile-file, no network tool on
    // PATH.
    let sources = UpSources {
        bin_src: &bin_src,
        cublas: &cublas,
        mtp: &mtp,
    };
    let opts = up_options_with(&fixture, sources, "rtx3080-16g", &["--no-fetch"]);
    let mut ctx = healthy_context(&opts);
    ctx.facts.tools.insert("curl".into(), false);
    ctx.facts.tools.insert("wget".into(), false);
    assert_the_plan_installs_the_embedded_table(&ctx).await;
    leleka_deploy::steps::provision_expert_profile(&ctx).unwrap();
    check_the_table_is_installed(&fixture, &ctx);
    check_the_replan_has_nothing_left(&opts);
}

async fn assert_the_plan_installs_the_embedded_table(ctx: &Context) {
    let steps = plan_steps(ctx, &gather_fs(ctx).await);
    let step = steps.iter().find(|s| s.id == "expert-profile").unwrap();
    assert_eq!(step.state.tag(), "todo", "{step:?}");
    assert!(
        step.state.why().contains("embedded in this binary"),
        "{step:?}"
    );
}

fn check_the_table_is_installed(fixture: &Fixture, ctx: &Context) {
    use leleka_deploy::expert_profile::{
        FileState, PINNED_BYTES, PINNED_SHA256, file_state, tier_report,
    };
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
}

fn check_the_replan_has_nothing_left(opts: &leleka_deploy::cli::UpOptions) {
    // Re-planned: nothing left to do.
    let steps = plan_steps(&healthy_context(opts), &FsState::default());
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
