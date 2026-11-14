//! Presets, the prompt chunk and the worker count that a host and a preset allow.

use super::{
    BTreeMap, CPU_WORKERS_ENV, GIB, MIB, Preset, apply, compute, gpu, host, laptop, prefill_capacity_for_budget,
    server, server_plan,
};

#[test]
fn the_prompt_chunk_follows_what_the_gpu_budget_can_lend() {
    assert_eq!(prefill_capacity_for_budget(15 * GIB), 8192);
    assert_eq!(prefill_capacity_for_budget(14 * GIB), 8192);
    assert_eq!(prefill_capacity_for_budget(13 * GIB), 6144);
    assert_eq!(prefill_capacity_for_budget(13 * GIB + 900 * MIB), 6144);
    assert_eq!(prefill_capacity_for_budget(12 * GIB), 3072);
    assert_eq!(prefill_capacity_for_budget(10 * GIB), 2048);
    // the laptop profile ships 6144 / 6144: it stays at the workstation preset's 13 GiB budget, goes down on a smaller
    // one and is never raised; the server profile (32,819,404,800 B, 30 whole GiB here) keeps its 8192
    let apply_with = |budget_gib: u64| {
        let mut profile = laptop();
        let mut env = BTreeMap::new();
        let plan = compute(
            &host(16, 48, 36),
            Some(&gpu(16384, 16384)),
            &profile,
            Preset::Dedicated,
        );
        profile.gpu_budget_bytes = budget_gib * GIB;
        apply(&plan, &mut profile, &mut env, true);
        (profile.prefill_capacity, profile.memory.prefix_cache_block)
    };
    assert_eq!(apply_with(13), (Some(6144), Some(6144)));
    assert_eq!(apply_with(15), (Some(6144), Some(6144)));
    assert_eq!(apply_with(12), (Some(3072), Some(3072)));
    assert_eq!(apply_with(10), (Some(2048), Some(2048)));
    check_the_server_profile_keeps_its_8192();
}

fn check_the_server_profile_keeps_its_8192() {
    let mut server = server();
    let plan = server_plan(&host(32, 121, 100), Preset::Dedicated);
    apply(&plan, &mut server, &mut BTreeMap::new(), false);
    assert_eq!(server.prefill_capacity, Some(8192));
}

#[test]
fn workers_never_exceed_the_physical_cores_but_the_hosts_where_those_are_known() {
    let mut laptop_host = host(16, 48, 36);
    laptop_host.cpu_physical_cores = 8;
    assert_eq!(
        compute(&laptop_host, None, &laptop(), Preset::Workstation).cpu_workers,
        Some(7),
        "8c/16t: 12 workers would put 5 of them on SMT siblings"
    );
    assert_eq!(
        compute(&host(16, 48, 36), None, &laptop(), Preset::Workstation).cpu_workers,
        Some(12),
        "physical cores unknown: unchanged"
    );
    check_the_16_core_server_is_unchanged();
    check_a_small_host_gets_one_worker();
}

fn check_the_16_core_server_is_unchanged() {
    let mut server_host = host(32, 121, 100);
    server_host.cpu_physical_cores = 16;
    assert_eq!(
        server_plan(&server_host, Preset::Dedicated).cpu_workers,
        Some(15),
        "the 16-core server is unchanged"
    );
}

fn check_a_small_host_gets_one_worker() {
    let mut small = host(2, 16, 8);
    small.cpu_physical_cores = 1;
    assert_eq!(
        compute(&small, None, &laptop(), Preset::Dedicated).cpu_workers,
        Some(1)
    );
}

#[test]
fn dedicated_takes_the_profile_and_caps_workers_at_the_useful_maximum() {
    let plan = compute(
        &host(32, 121, 100),
        Some(&gpu(32607, 32100)),
        &server(),
        Preset::Dedicated,
    );
    assert_eq!(plan.cpu_workers, Some(15));
    assert_eq!(plan.gpu_budget_bytes, server().gpu_budget_bytes);
    assert_eq!(plan.ram_floors_mib, None);
    assert!(plan.problems.is_empty());
}

#[test]
fn workstation_leaves_cores_ram_and_vram_on_the_server() {
    let plan = compute(
        &host(32, 121, 100),
        Some(&gpu(32607, 32100)),
        &server(),
        Preset::Workstation,
    );
    assert_eq!(
        plan.cpu_workers,
        Some(15),
        "32 cores - 8 left free = 24, capped at the pool's 15"
    );
    assert_eq!(
        plan.gpu_budget_bytes,
        29 * GIB,
        "32100 MiB free - 2048 MiB, rounded down to GiB"
    );
    assert_eq!(plan.ram_floors_mib, Some((16384, 8192)));
    assert!(plan.problems.is_empty(), "{:?}", plan.problems);
    let mut profile = server();
    let mut env = BTreeMap::new();
    apply(&plan, &mut profile, &mut env, false);
    assert_eq!(profile.gpu_budget_bytes, 29 * GIB);
    assert_eq!(profile.memory.soft_floor_mib, Some(16384));
    assert_eq!(profile.memory.hard_floor_mib, Some(8192));
    assert_eq!(env.get(CPU_WORKERS_ENV).map(String::as_str), Some("15"));
}

#[test]
fn workstation_on_a_16_thread_laptop_leaves_four_cores_and_scales_the_ram_target() {
    let plan = compute(
        &host(16, 24, 21),
        Some(&gpu(16384, 15500)),
        &laptop(),
        Preset::Workstation,
    );
    assert_eq!(plan.cpu_workers, Some(12), "16 threads - 4 left free");
    assert_eq!(plan.ram_floors_mib, Some((8192, 4096)));
    assert_eq!(plan.gpu_budget_bytes, 13 * GIB);
    assert!(plan.problems.is_empty(), "{:?}", plan.problems);
    let small = compute(
        &host(8, 24, 21),
        Some(&gpu(16384, 15500)),
        &laptop(),
        Preset::Workstation,
    );
    assert_eq!(small.cpu_workers, Some(4));
}

#[test]
fn an_unachievable_workstation_vram_target_is_a_problem_not_a_silent_shrink() {
    let plan = compute(
        &host(16, 24, 21),
        Some(&gpu(16384, 9000)),
        &laptop(),
        Preset::Workstation,
    );
    assert!(!plan.problems.is_empty());
    let dedicated = compute(
        &host(16, 24, 21),
        Some(&gpu(16384, 9000)),
        &laptop(),
        Preset::Dedicated,
    );
    assert!(dedicated.problems.is_empty());
}

#[test]
fn explicit_values_win_and_floors_are_only_raised() {
    let plan = compute(
        &host(32, 121, 100),
        Some(&gpu(32607, 32100)),
        &server(),
        Preset::Workstation,
    );
    let mut profile = server();
    profile.memory.soft_floor_mib = Some(30000);
    profile
        .engine_env
        .insert(CPU_WORKERS_ENV.into(), "3".into());
    let mut env = BTreeMap::new();
    apply(&plan, &mut profile, &mut env, true);
    assert_eq!(
        profile.gpu_budget_bytes,
        server().gpu_budget_bytes,
        "--gpu-budget-gib wins"
    );
    assert_eq!(profile.memory.soft_floor_mib, Some(30000));
    assert_eq!(
        profile.memory.hard_floor_mib,
        Some(8192),
        "floors are only ever raised"
    );
    assert!(env.is_empty());
}

#[test]
fn unknown_core_count_leaves_the_engine_default() {
    let plan = compute(&host(0, 121, 100), None, &server(), Preset::Workstation);
    assert_eq!(plan.cpu_workers, None);
}

#[test]
fn presets_parse_and_default_to_dedicated() {
    assert_eq!(Preset::default(), Preset::Dedicated);
    assert_eq!(Preset::parse("workstation").unwrap(), Preset::Workstation);
    assert!(Preset::parse("x").is_err());
}
