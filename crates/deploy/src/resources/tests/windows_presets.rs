//! The Windows forms: page-locked experts from the free RAM and the workstation preset.

use super::{BTreeMap, Facts, MAPPED_WORKING_SET_ENV, Preset, ResourcePlan, apply, compute, gpu, host, laptop};

#[test]
fn the_windows_file_backed_form_sizes_its_page_locked_experts_from_the_free_ram() {
    let mut windows = host(16, 48, 34);
    windows.os = "windows".into();
    let plan = compute(
        &windows,
        Some(&gpu(16384, 16175)),
        &laptop(),
        Preset::Dedicated,
    );
    assert_eq!(
        plan.resident_budget_gib,
        Some(11),
        "34 GiB free - 12 for the desktop - 11 for the engine's pools"
    );
    let mut profile = laptop();
    let mut env = BTreeMap::new();
    apply(&plan, &mut profile, &mut env, false);
    assert_eq!(profile.memory.resident_budget_gib, Some(11));
    assert_eq!(
        (profile.memory.soft_floor_mib, profile.memory.hard_floor_mib),
        (Some(3072), Some(1536)),
        "Windows lowers the Linux floors of the laptop profile"
    );
    check_an_explicit_value_wins(&windows);
    check_linux_hosts_are_left_alone();
    check_a_squeezed_host_gets_zero();
}

fn check_an_explicit_value_wins(windows: &Facts) {
    // an explicit profile value wins, and Linux hosts are left alone
    let mut explicit = laptop();
    explicit.memory.resident_budget_gib = Some(16);
    assert_eq!(
        compute(windows, None, &explicit, Preset::Dedicated).resident_budget_gib,
        None
    );
}

fn check_linux_hosts_are_left_alone() {
    assert_eq!(
        compute(&host(16, 48, 34), None, &laptop(), Preset::Dedicated).resident_budget_gib,
        None
    );
}

fn check_a_squeezed_host_gets_zero() {
    // a squeezed machine gets zero, not an underflow
    let mut squeezed = host(16, 48, 6);
    squeezed.os = "windows".into();
    assert_eq!(
        compute(&squeezed, None, &laptop(), Preset::Dedicated).resident_budget_gib,
        Some(0)
    );
}

#[test]
fn the_windows_workstation_preset_leaves_the_desktop_more_and_keeps_its_floors() {
    let mut windows = host(16, 48, 34);
    windows.os = "windows".into();
    let plan = compute(
        &windows,
        Some(&gpu(16384, 16175)),
        &laptop(),
        Preset::Workstation,
    );
    assert_eq!(
        plan.resident_budget_gib,
        Some(5),
        "34 GiB free - 18 for the agent, IDE and browser - 11 for the engine's pools"
    );
    assert_eq!(
        plan.windows_floors_mib, None,
        "the workstation floors are not lowered to the dedicated Windows values"
    );
    assert_eq!(plan.mapped_working_set_gib, Some(8));
    check_the_applied_floors_and_working_set(&plan);
    check_dedicated_preset_is_unchanged(&windows);
}

fn check_the_applied_floors_and_working_set(plan: &ResourcePlan) {
    let mut profile = laptop();
    let mut env = BTreeMap::new();
    apply(plan, &mut profile, &mut env, false);
    assert_eq!(
        profile.memory.soft_floor_mib,
        Some(8 * 1024),
        "Windows workstation keeps 8 GiB available (12 GiB left the prefix cache no budget)"
    );
    assert_eq!(profile.memory.hard_floor_mib, Some(4 * 1024));
    assert_eq!(
        env.get(MAPPED_WORKING_SET_ENV).map(String::as_str),
        Some("8")
    );
}

fn check_dedicated_preset_is_unchanged(windows: &Facts) {
    // the dedicated preset on the same host is unchanged
    let dedicated = compute(windows, None, &laptop(), Preset::Dedicated);
    assert_eq!(
        (
            dedicated.resident_budget_gib,
            dedicated.mapped_working_set_gib
        ),
        (Some(11), None)
    );
}
