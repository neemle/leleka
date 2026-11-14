//! Tests of the memory plan: auto and explicit cache sizing, refusals with numbers and advice (also WSL), blind
//! hosts without telemetry, VRAM fit, enforcement off, and caps that never grow while auto budgets do.

use super::*;
use crate::host::FakeProc;

fn host(total_kib: u64, avail_kib: u64) -> HostFacts {
    HostFacts::probe(&FakeProc::default().with(
        "/proc/meminfo",
        &format!("MemTotal: {total_kib} kB\nMemAvailable: {avail_kib} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"),
    ))
}
const fn g(n: u64) -> u64 {
    n * GIB
}

/// The 5090 server before the engine allocates: 121 GiB, the sealed memfd resident, ~67 GB available.
fn server_input(available_gib: u64) -> PlanInput {
    PlanInput {
        host: host(124_112_000, available_gib * 1024 * 1024),
        policy: Policy::for_host(g(121), false),
        kar: KarForm::MemfdInherited { bytes: 55_295_529_472 },
        fixed: vec![
            FixedItem::new("expert_bank", 54_000_000_000, Space::HostPinned, "routed experts of shard 0"),
            FixedItem::new("kv_host", 3_321_901_056, Space::HostPinned, "12 layers x 262144 cells x 1056 B"),
            FixedItem::new("rings", 2 * g(1), Space::HostPinned, "staging rings"),
        ],
        prefix: CacheWish::Auto,
        conversation_checkpoints: 6,
        checkpoint_bytes: 118 * MIB,
        resident_complement: None,
        vram: Some(VramFacts { free: g(31), total: g(32) }),
        vram_budget: g(24),
        vram_fixed_estimate: None,
    }
}

#[test]
fn the_5090_server_gets_an_auto_prefix_cache_from_what_is_left() {
    let plan = plan(&server_input(75)).unwrap();
    // 75 GiB - (54e9 + 3.32e9 + 2 GiB) = ~19.3 GiB left; soft 4 + reserve 1 -> 14.3 GiB elastic; 75% -> ~10.7 GiB
    assert!(plan.available_after_fixed.unwrap() > g(19) && plan.available_after_fixed.unwrap() < g(20), "{plan:?}");
    assert!(plan.prefix_bytes > g(10) && plan.prefix_bytes < g(11), "{}", plan.prefix_bytes);
    assert_eq!(plan.prefix_bytes % MIB, 0);
    assert_eq!(plan.soft_floor, g(4));
    assert_eq!(plan.hard_floor, g(2));
    assert!(!plan.blind);
}

#[test]
fn a_host_that_cannot_hold_the_fixed_footprint_is_refused_with_numbers_and_advice() {
    let refusal = plan(&server_input(58)).unwrap_err();
    assert_eq!(refusal.code, "host_ram");
    let text = refusal.to_string();
    assert!(text.contains("available = 58.00 GiB"), "{text}");
    assert!(text.contains("fixed host footprint = 55.") || text.contains("fixed host footprint = 56."), "{text}");
    assert!(text.contains("--expert-source mapped") && text.contains("--kar-archive-file"), "{text}");
    assert!(refusal.numbers.iter().any(|(n, v)| n == "short by" && *v > 0));
}

#[test]
fn a_second_model_process_beside_the_holder_is_refused() {
    // history (1): the 55 GB memfd is resident and a second process asks for its own 54 GB bank with ~20 GiB available
    let refusal = plan(&server_input(20)).unwrap_err();
    assert_eq!(refusal.code, "host_ram");
    assert!(refusal.message.contains("below the"));
}

#[test]
fn creating_the_memfd_ourselves_counts_against_available() {
    let mut input = server_input(75);
    input.kar = KarForm::MemfdToCreate { bytes: 55_295_529_472 };
    assert_eq!(plan(&input).unwrap_err().code, "host_ram");
    input.host = host(124_112_000, 140 * 1024 * 1024);
    let ok = plan(&input).unwrap();
    assert_eq!(ok.kar_to_create, 55_295_529_472);
    assert!(ok.prefix_bytes > 0);
}

#[test]
fn an_explicit_cache_larger_than_the_elastic_memory_is_clamped_and_reported() {
    let mut input = server_input(75);
    input.prefix = CacheWish::Bytes(g(40));
    let p = plan(&input).unwrap();
    assert!(p.prefix_bytes < g(15), "{}", p.prefix_bytes);
    assert!(p.notes.iter().any(|n| n.contains("clamped")), "{:?}", p.notes);
    input.prefix = CacheWish::Bytes(g(2));
    assert_eq!(plan(&input).unwrap().prefix_bytes, g(2));
}

#[test]
fn the_resident_complement_is_served_first_and_the_prefix_cache_gets_the_rest() {
    let mut input = server_input(75);
    input.resident_complement = Some(g(8));
    let p = plan(&input).unwrap();
    assert_eq!(p.resident_complement_bytes, g(8));
    let without = plan(&server_input(75)).unwrap();
    assert!(p.prefix_bytes < without.prefix_bytes);
    input.resident_complement = Some(g(100));
    let p = plan(&input).unwrap();
    assert!(p.resident_complement_bytes < g(15) && p.prefix_bytes == 0, "{p:?}");
}

#[test]
fn the_conversation_cache_shrinks_instead_of_overrunning() {
    let mut input = server_input(75);
    input.prefix = CacheWish::Off;
    assert_eq!(plan(&input).unwrap().conversation_checkpoints, 6);
    input.checkpoint_bytes = g(4);
    let p = plan(&input).unwrap();
    assert_eq!(p.conversation_checkpoints, 3, "14.3 GiB elastic / 4 GiB");
    assert!(p.notes.iter().any(|n| n.contains("reduced")));
}

#[test]
fn missing_telemetry_turns_the_caches_off_and_marks_the_plan_blind() {
    let mut input = server_input(75);
    input.host = HostFacts::probe(&FakeProc::default());
    let p = plan(&input).unwrap();
    assert!(p.blind);
    assert_eq!((p.prefix_bytes, p.conversation_checkpoints), (0, 0));
}

#[test]
fn the_laptop_profile_with_a_file_archive_and_mapped_experts_fits_in_wsl() {
    // RTX 3080 laptop, WSL2 with ~38 GiB, mapped experts: only the pinned K/V image and the rings are fixed
    let mut input = server_input(35);
    input.host = host(39_800_000, 35 * 1024 * 1024);
    input.policy = Policy::for_host(g(38), true);
    input.kar = KarForm::File { bytes: 55_295_529_472 };
    input.fixed = vec![FixedItem::new("kv_host", 2 * g(1), Space::HostPinned, "12 x cells x 1056")];
    let p = plan(&input).unwrap();
    assert!(p.prefix_bytes > g(15) && p.prefix_bytes <= g(24), "{}", p.prefix_bytes);
}

#[test]
fn wsl_refusals_carry_the_wslconfig_advice() {
    let mut input = server_input(40);
    input.host.wsl = true;
    let text = plan(&input).unwrap_err().to_string();
    assert!(text.contains(".wslconfig"), "{text}");
}

#[test]
fn enforcement_off_turns_a_refusal_into_a_logged_note() {
    let mut input = server_input(58);
    input.policy.enforce = false;
    let p = plan(&input).unwrap();
    assert!(p.notes.iter().any(|n| n.contains("ENFORCEMENT OFF")));
    assert_eq!(p.prefix_bytes, 0);
}

#[test]
fn a_vram_estimate_that_does_not_fit_refuses_and_a_missing_one_only_warns() {
    let mut input = server_input(75);
    input.vram = Some(VramFacts { free: g(10), total: g(32) });
    let p = plan(&input).unwrap();
    assert!(p.notes.iter().any(|n| n.contains("--gpu-budget")), "{:?}", p.notes);
    input.vram_fixed_estimate = Some(g(20));
    let r = plan(&input).unwrap_err();
    assert_eq!(r.code, "vram");
    assert!(r.to_string().contains("vram free = 10.00 GiB"));
}

#[test]
fn auto_budget_at_open_follows_the_same_rule_and_fails_closed() {
    let p = Policy::for_host(g(121), false);
    assert_eq!(auto_prefix_budget(None, &p, 0), 0);
    assert_eq!(auto_prefix_budget(Some(g(5)), &p, 0), 0);
    // job 922: 22 GiB available at open
    let b = auto_prefix_budget(Some(g(22)), &p, 0);
    assert!(b >= g(12) && b < g(13), "{b}"); // (22 - 4 - 2) x 75%
    assert!(auto_prefix_budget(Some(g(22)), &p, g(8)) < b);
    // the real Codex CRM session (e2e job 945): 14,064 MiB available at open. The old rule granted 7,476 MiB and the
    // host sat at 7.4 GiB available once the cache was full; the governor keeps soft floor + reserve (6 GiB) out and
    // takes 75% of the rest
    let crm = auto_prefix_budget(Some(14_064 * MIB), &p, 0);
    assert!(crm > 5 * GIB + 800 * MIB && crm < 6 * GIB + 100 * MIB, "{crm}");
    assert!(14_064 * MIB - crm > 7 * GIB + 900 * MIB, "at least ~8 GiB stays available with the cache full");
    assert_eq!(auto_prefix_budget(Some(g(1000)), &p, 0), g(96));
}

#[test]
fn floors_scale_with_very_large_hosts_only() {
    let small = Policy::for_host(g(38), true);
    assert_eq!((small.soft_floor, small.hard_floor), (g(4), g(2)));
    let big = Policy::for_host(g(1024), false);
    assert_eq!(big.soft_floor, g(32));
    assert_eq!(big.hard_floor, g(16));
}

#[test]
fn an_explicit_cap_never_grows_when_ram_is_freed_but_auto_does() {
    let p = Policy::for_host(g(121), false);
    let cap = 6144 * MIB;
    // the 5090 at turn 5 today (MemAvailable 8.6 GiB after the stack opened is the PLAN's view of the open-time figure
    // ~14 GiB)
    let before = 14_064 * MIB;
    // the sparse memfd frees ~36.6 GiB of shmem: MemAvailable at open rises by that much
    let after = before + 36_600 * MIB;
    let (granted_before, _) = explicit_prefix_budget(cap, Some(before), &p, 0);
    let (granted_after, elastic_after) = explicit_prefix_budget(cap, Some(after), &p, 0);
    assert_eq!(
        granted_before,
        cap - cap % MIB,
        "inside the cap today: the cap is the budget (auto would give {} MiB)",
        auto_prefix_budget(Some(before), &p, 0) >> 20
    );
    assert_eq!(granted_after, cap, "freed RAM does not grow an explicit cap");
    assert!(elastic_after > 40 * GIB);
    // the hazard the cap exists for: auto would hand the freed memory to the cache
    assert!(auto_prefix_budget(Some(after), &p, 0) > 30 * GIB);
    // the same for the startup plan: 37 GiB more available, the same explicit cap, a bigger auto cache
    let mut small_input = server_input(75);
    small_input.prefix = CacheWish::Bytes(cap);
    let mut big_input = server_input(75 + 37);
    big_input.prefix = CacheWish::Bytes(cap);
    assert_eq!((plan(&small_input).unwrap().prefix_bytes, plan(&big_input).unwrap().prefix_bytes), (cap, cap));
    small_input.prefix = CacheWish::Auto;
    big_input.prefix = CacheWish::Auto;
    assert!(plan(&big_input).unwrap().prefix_bytes > plan(&small_input).unwrap().prefix_bytes + 20 * GIB);
}

#[test]
fn an_explicit_cap_is_clamped_to_the_host_and_fails_closed_without_telemetry() {
    let p = Policy::for_host(g(121), false);
    // 5 GiB available: below soft floor + reserve (6 GiB), nothing elastic
    assert_eq!(explicit_prefix_budget(6144 * MIB, Some(g(5)), &p, 0).0, 0);
    // 9 GiB available: 3 GiB elastic
    assert_eq!(explicit_prefix_budget(6144 * MIB, Some(g(9)), &p, 0), (g(3), g(3)));
    // pinned complement pending comes off first
    assert_eq!(explicit_prefix_budget(6144 * MIB, Some(g(9)), &p, g(2)).0, g(1));
    assert_eq!(explicit_prefix_budget(6144 * MIB, None, &p, 0), (0, 0));
    // the grant is whole MiB
    assert_eq!(explicit_prefix_budget(MIB + 1, Some(g(100)), &p, 0).0, MIB);
}
