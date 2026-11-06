//! A budget change or a preset is planned against the host and keeps everything else.

use super::*;

#[test]
fn a_budget_change_is_planned_against_the_host_and_keeps_everything_else() {
    let config = server_config();
    let planned = plan(
        &config,
        &request(Some(24), None, json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert!(!planned.unchanged);
    assert_eq!(planned.config.profile.gpu_budget_bytes, 24 * GIB);
    assert_eq!(
        planned
            .config
            .base_profile
            .as_ref()
            .unwrap()
            .gpu_budget_bytes,
        24 * GIB
    );
    assert_eq!(
        planned.config.profile.context_tokens,
        config.profile.context_tokens
    );
    assert_eq!(planned.config.preset, Preset::Dedicated);
    let args = planned
        .config
        .engine_args(crate::config::KarArg::Fd)
        .join(" ");
    assert!(
        args.contains(&format!("--gpu-budget {}", 24 * GIB)),
        "{args}"
    );
    check_same_budget_is_a_noop(&planned.config);
}

/// The same budget again is a no-op, not a five-minute restart
/// (the shipped 5090 budget is 31,299 MiB, which a whole-GiB request cannot restate: the no-op is checked on the 24
/// GiB just planned).
fn check_same_budget_is_a_noop(planned: &RunConfig) {
    let same = plan(
        planned,
        &request(Some(24), None, json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert!(same.unchanged, "the profile already has a 24 GiB budget");
}

#[test]
fn the_workstation_preset_applies_and_dedicated_undoes_it() {
    let config = server_config();
    let to_workstation = plan(
        &config,
        &request(None, Some(Preset::Workstation), json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    let ws = &to_workstation.config;
    assert_eq!(ws.preset, Preset::Workstation);
    assert_eq!(
        ws.profile.gpu_budget_bytes,
        29 * GIB,
        "32100 MiB free minus the 2 GiB left to the desktop"
    );
    assert_eq!(ws.profile.memory.soft_floor_mib, Some(16384));
    assert_eq!(
        ws.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
        Some("15")
    );
    // back: the unmodified profile is restored from the recorded base
    let back = plan(
        ws,
        &request(None, Some(Preset::Dedicated), json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert_eq!(back.config.profile, config.profile);
    assert_eq!(back.config.preset, Preset::Dedicated);
    // `--gpu-budget-gib N --preset workstation`: the explicit budget is what the engine gets, if the preset allows it
    let both = plan(
        &config,
        &request(Some(24), Some(Preset::Workstation), json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert_eq!(both.config.profile.gpu_budget_bytes, 24 * GIB);
    assert_eq!(both.config.preset, Preset::Workstation);
    assert_eq!(both.config.profile.memory.soft_floor_mib, Some(16384));
}

#[test]
fn an_old_installation_without_a_recorded_base_cannot_undo_the_workstation_preset() {
    let mut config = server_config();
    config.base_profile = None;
    config.preset = Preset::Workstation;
    let error = plan(
        &config,
        &request(None, Some(Preset::Dedicated), json!({})),
        &big_host(),
        true,
    )
    .unwrap_err();
    assert!(error.contains("leleka up --preset dedicated"), "{error}");
    // staying on workstation, or going to it from dedicated, works without a base
    assert!(
        plan(
            &config,
            &request(Some(20), None, json!({})),
            &big_host(),
            true
        )
        .is_ok()
    );
    config.preset = Preset::Dedicated;
    assert!(
        plan(
            &config,
            &request(None, Some(Preset::Workstation), json!({})),
            &big_host(),
            true
        )
        .is_ok()
    );
}

#[test]
fn the_resident_archive_is_not_charged_twice_to_the_host() {
    // 121 GiB host, 66 GiB available *with* the 55 GB memfd already resident (what the supervisor sees): fits the dedicated preset
    let config = server_config();
    assert!(
        plan(
            &config,
            &request(Some(20), None, json!({})),
            &host(32, 121, 66, vec![gpu(32607, 32100)]),
            true
        )
        .is_ok()
    );
    // a profile that reads the archive from a file keeps charging it to the planner as before
    let mut file = server_config();
    file.profile.kar_source = KarSource::File;
    file.base_profile = Some(file.profile.clone());
    assert!(
        plan(
            &file,
            &request(Some(20), None, json!({})),
            &host(32, 121, 40, vec![gpu(32607, 32100)]),
            false
        )
        .is_ok()
    );
}
