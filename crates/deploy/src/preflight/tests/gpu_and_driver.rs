//! The GPU, driver, binaries and CUDA library checks of a healthy and an unhealthy server.

use super::{ExpertProfileState, Level, Profile, evaluate, level_of, needs, server_facts};

#[test]
fn the_expert_tier_is_always_reported_on_or_off() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let report_for = |state: Option<ExpertProfileState>| {
        let mut n = needs();
        n.expert_profile = state;
        evaluate(&server_facts(), &profile, &n)
    };
    let report = report_for(Some(ExpertProfileState::Valid));
    assert_eq!(level_of(&report, "expert-profile"), Level::Pass);
    assert!(report.render().contains("ON:") && report.render().contains("8f59b4aa...388975baf"));
    for (state, needle) in [
        (ExpertProfileState::Absent, "OFF until installed"),
        (
            ExpertProfileState::WrongDigest,
            "does not have the pinned sha256",
        ),
        (ExpertProfileState::OptedOut, "--no-expert-tier was given"),
    ] {
        let report = report_for(Some(state));
        assert_eq!(level_of(&report, "expert-profile"), Level::Warn);
        let text = report.render();
        assert!(text.contains("OFF") && text.contains(needle), "{text}");
    }
    // an absent table names the way out
    assert!(
        report_for(Some(ExpertProfileState::Absent))
            .render()
            .contains("--expert-profile-file")
    );
}

#[test]
fn healthy_server_passes_everything() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let report = evaluate(&server_facts(), &profile, &needs());
    assert!(!report.failed(), "{}", report.render());
    assert_eq!(level_of(&report, "arch"), Level::Pass);
    assert_eq!(level_of(&report, "memfd"), Level::Pass);
}

#[test]
fn old_driver_and_busy_gpu_fail_with_actionable_text() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.gpus[0].driver = "580.65.06".into();
    facts.gpus[0].vram_free_mib = 9000;
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "driver"), Level::Fail);
    assert_eq!(level_of(&report, "vram"), Level::Fail);
    let text = report.render();
    assert!(text.contains("580.65.06 is older than 595"), "{text}");
    assert!(text.contains("--gpu-budget-gib"), "{text}");
}

#[test]
fn a_running_lab_holder_is_named_as_the_reason_the_gpu_is_taken() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.gpus[0].vram_free_mib = 1200;
    facts.lab_holder = true;
    let text = evaluate(&facts, &profile, &needs()).render();
    assert!(
        text.contains("kar_holder") && text.contains("Lab mode"),
        "{text}"
    );
    facts.lab_holder = false;
    let text = evaluate(&facts, &profile, &needs()).render();
    assert!(
        !text.contains("kar_holder") && text.contains("--gpu-budget-gib"),
        "{text}"
    );
}

#[test]
fn no_gpu_names_the_wsl_remedy_under_wsl() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = server_facts();
    facts.gpus.clear();
    facts.nvidia_smi_found = false;
    facts.wsl = true;
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "gpu"), Level::Fail);
    assert!(report.render().contains("Windows driver"));
}

#[test]
fn sm86_card_needs_binaries_with_the_companion_feature() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = server_facts();
    facts.gpus[0].sm = Some(86);
    facts.gpus[0].vram_total_mib = 16384;
    facts.gpus[0].vram_free_mib = 15000;
    let mut n = needs();
    n.binary_has_sm86 = Some(false);
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "arch"),
        Level::Fail
    );
    n.binary_has_sm86 = None;
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "arch"),
        Level::Warn
    );
}

#[test]
fn missing_cublas_is_fixable_unless_the_tools_are_missing_too() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.libs.insert("libcublas.so.12".into(), None);
    facts.libs.insert("libcublasLt.so.12".into(), None);
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &needs()), "cublas"),
        Level::Warn
    );
    facts.tools.insert("xz".into(), false);
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &needs()), "cublas"),
        Level::Fail
    );
    let mut n = needs();
    n.may_install_cublas = false;
    facts.tools.insert("xz".into(), true);
    let report = evaluate(&facts, &profile, &n);
    assert_eq!(level_of(&report, "cublas"), Level::Fail);
    assert!(report.render().contains("--cublas-dir"));
}
