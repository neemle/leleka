//! The startup budget: one pure function from what the host has and what the runtime will allocate to either a plan
//! (cache budgets sized from what is left) or a refusal with the numbers and what to change.
//!
//! ```text
//! available (MemAvailable, cgroup headroom)          A
//!   - sealed KAR memfd still to be created           (0 when inherited: already resident)
//!   - fixed host items still to be allocated         F   expert bank, pinned K/V image, staging rings, pool scratch
//!   = after the fixed footprint                      R = A - F
//! refuse when R < soft_floor + reserve
//! elastic = R - soft_floor - reserve                 what the caches may grow into
//!   resident complement (explicit)  <= elastic
//!   prefix cache (auto: share% of the rest, capped)  or conversation checkpoints (when no prefix cache)
//! ```
//! The two floors then drive the runtime monitor ([`crate::pressure`]): below `soft_floor` the caches shed, below
//! `hard_floor` new requests are refused.

use crate::host::{HostFacts, wsl_advice};
use crate::inventory::Space;
use serde::Serialize;

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// Thresholds and shares. `for_host` derives them from the machine; every field is an operator override point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Policy {
    /// Below this much available memory the caches shed.
    pub soft_floor: u64,
    /// Below this new requests are refused with 503 `memory_pressure`.
    pub hard_floor: u64,
    /// Slack kept on top of `soft_floor` after the fixed footprint for the transients of one request
    /// (a conversation checkpoint is ~118 MB, a prefix node state ~127 MB, import staging) and for lazy growth the plan does not model.
    /// It is also the margin above the soft floor at which the caches stop admitting (see `Policy::admit_floor`).
    pub reserve: u64,
    /// Leaving a level needs this much margin above its threshold.
    pub hysteresis: u64,
    /// Share of the elastic memory an `auto` prefix cache takes, percent.
    pub cache_share_percent: u64,
    /// Ceiling of an `auto` prefix cache.
    pub prefix_cap: u64,
    /// An `auto` cache smaller than this is off.
    pub min_useful_cache: u64,
    /// PSI is system wide and is raised by any reader streaming a file through the page cache (job 910: a `dd` of the KAR file drove `full` to
    /// 5.2% with 68 GiB available), so it only counts while available memory is below this; above it the stalls are not about us.
    pub psi_guard_available: u64,
    /// PSI `some avg10` (percent of time stalled) that starts shedding.
    pub psi_some_shed: f64,
    /// PSI `full avg10` that starts refusing requests.
    pub psi_full_reject: f64,
    /// Swap-out rate (pages/s, system wide) that starts shedding.
    pub swapout_pages_per_s_shed: u64,
    /// VRAM kept free for what the context does not account (cuBLAS workspaces, graphs, driver).
    pub vram_headroom: u64,
    /// Refuse to start when the fixed footprint does not fit (false: log it and go on).
    pub enforce: bool,
}

impl Policy {
    /// Below this much available memory a cache stops admitting new entries (before anything has to be shed): `soft_floor + reserve`.
    pub fn admit_floor(&self) -> u64 {
        self.soft_floor.saturating_add(self.reserve)
    }
    /// 4 GiB soft / 2 GiB hard floors (more on very large hosts), 75% of the elastic memory to an auto cache.
    pub fn for_host(mem_total: u64, laptop: bool) -> Self {
        Self {
            soft_floor: (4 * GIB).max(mem_total / 32 / MIB * MIB),
            hard_floor: (2 * GIB).max(mem_total / 64 / MIB * MIB),
            // 2 GiB: the first long request and the cache's own overhead grew the process by ~1 GiB beyond the plan in the real Codex CRM session (job 945)
            reserve: 2 * GIB,
            hysteresis: GIB,
            cache_share_percent: 75,
            prefix_cap: if laptop { 24 * GIB } else { 96 * GIB },
            min_useful_cache: GIB,
            psi_guard_available: 3 * (4 * GIB).max(mem_total / 32 / MIB * MIB),
            psi_some_shed: 20.0,
            psi_full_reject: 5.0,
            swapout_pages_per_s_shed: 25_000,
            vram_headroom: 512 * MIB,
            enforce: true,
        }
    }
}

/// What the operator asked of a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheWish {
    Off,
    Auto,
    Bytes(u64),
}

/// How the sealed KAR archive is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KarForm {
    /// Inherited sealed memfd, already resident (already out of `MemAvailable`).
    MemfdInherited { bytes: u64 },
    /// This process creates the memfd: its bytes are still to be taken from `MemAvailable`.
    MemfdToCreate { bytes: u64 },
    /// A read-only file (laptop profile): the OS file cache holds what is read.
    File { bytes: u64 },
}

/// A host allocation the runtime has yet to make.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FixedItem {
    pub name: String,
    pub bytes: u64,
    pub space: Space,
    pub formula: String,
}

impl FixedItem {
    pub fn new(name: &str, bytes: u64, space: Space, formula: &str) -> Self {
        Self { name: name.to_owned(), bytes, space, formula: formula.to_owned() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VramFacts {
    pub free: u64,
    pub total: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanInput {
    pub host: HostFacts,
    pub policy: Policy,
    pub kar: KarForm,
    pub fixed: Vec<FixedItem>,
    pub prefix: CacheWish,
    /// Conversation checkpoints (`--prompt-cache N`), used only when there is no prefix cache.
    pub conversation_checkpoints: u64,
    pub checkpoint_bytes: u64,
    /// `--resident-budget-gib` in bytes (pinned complement of the expert bank), if asked.
    pub resident_complement: Option<u64>,
    pub vram: Option<VramFacts>,
    /// The context's declared device budget (`--gpu-budget`).
    pub vram_budget: u64,
    /// A measured lower bound of the device footprint; `None` = only warn.
    pub vram_fixed_estimate: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VramPlan {
    pub free: u64,
    pub total: u64,
    pub budget: u64,
    pub headroom: u64,
}

/// A granted budget.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Plan {
    pub available_before: Option<u64>,
    pub kar_to_create: u64,
    pub fixed_bytes: u64,
    pub fixed: Vec<FixedItem>,
    pub available_after_fixed: Option<u64>,
    pub elastic: u64,
    pub resident_complement_bytes: u64,
    pub prefix_bytes: u64,
    pub conversation_checkpoints: u64,
    pub conversation_bytes: u64,
    pub soft_floor: u64,
    pub hard_floor: u64,
    pub policy: Policy,
    /// Telemetry was missing: caches are off, the monitor sheds.
    pub blind: bool,
    pub vram: Option<VramPlan>,
    /// Everything the plan changed from what was asked, and every warning.
    pub notes: Vec<String>,
}

/// A refusal to start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Refusal {
    pub code: &'static str,
    pub message: String,
    pub numbers: Vec<(String, u64)>,
    pub advice: Vec<String>,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "memory budget refused ({}): {}", self.code, self.message)?;
        for (name, bytes) in &self.numbers {
            write!(f, "; {name} = {}", gib(*bytes))?;
        }
        for a in &self.advice {
            write!(f, "; change: {a}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Refusal {}

pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

/// The device check, run when the device is first visible: refuses when a measured fixed footprint does not fit in the free
/// VRAM, otherwise only notes a free VRAM below the declared budget. The note (if any) is returned.
pub fn check_vram(policy: &Policy, vram: VramFacts, budget: u64, fixed_estimate: Option<u64>) -> Result<(VramPlan, Option<String>), Refusal> {
    let plan = VramPlan { free: vram.free, total: vram.total, budget, headroom: policy.vram_headroom };
    if let Some(estimate) = fixed_estimate
        && plan.free < estimate.saturating_add(plan.headroom) && policy.enforce {
            return Err(Refusal {
                code: "vram",
                message: format!("the device footprint does not fit: {} free of {} total", gib(plan.free), gib(plan.total)),
                numbers: vec![
                    ("vram free".into(), plan.free),
                    ("vram fixed footprint".into(), estimate),
                    ("vram headroom".into(), plan.headroom),
                ],
                advice: vec![
                    "stop the other GPU processes (nvidia-smi)".into(),
                    "lower --gpu-budget / the expert slots / --kv-resident".into(),
                ],
            });
        }
    let note = (plan.free < plan.budget).then(|| {
        format!(
            "VRAM free {} is below the declared --gpu-budget {}: the stack may run out of device memory while it opens",
            gib(plan.free),
            gib(plan.budget)
        )
    });
    Ok((plan, note))
}

/// The budget. Pure: no file system, no clock.
pub fn plan(input: &PlanInput) -> Result<Plan, Refusal> {
    let policy = input.policy;
    let mut notes: Vec<String> = Vec::new();
    let fixed_bytes: u64 = input.fixed.iter().filter(|i| i.space.is_host()).map(|i| i.bytes).sum();
    let kar_to_create = match input.kar {
        KarForm::MemfdToCreate { bytes } => bytes,
        KarForm::MemfdInherited { .. } | KarForm::File { .. } => 0,
    };
    let vram = match input.vram {
        Some(v) => {
            let (plan, note) = check_vram(&policy, v, input.vram_budget, input.vram_fixed_estimate)?;
            notes.extend(note);
            Some(plan)
        }
        None => None,
    };
    let Some(available) = input.host.effective_available() else {
        notes.push("host memory telemetry is unavailable (MemAvailable): caches are off and the monitor sheds (fail closed)".into());
        return Ok(Plan {
            available_before: None,
            kar_to_create,
            fixed_bytes,
            fixed: input.fixed.clone(),
            available_after_fixed: None,
            elastic: 0,
            resident_complement_bytes: 0,
            prefix_bytes: 0,
            conversation_checkpoints: 0,
            conversation_bytes: 0,
            soft_floor: policy.soft_floor,
            hard_floor: policy.hard_floor,
            policy,
            blind: true,
            vram,
            notes,
        });
    };
    let needs = fixed_bytes.saturating_add(kar_to_create);
    let required_after = policy.soft_floor.saturating_add(policy.reserve);
    let after = available.checked_sub(needs);
    if after.is_none_or(|r| r < required_after) {
        let mut advice = vec![
            "free host memory (stop other processes; `free -g` and the MemAvailable line of /proc/meminfo)".into(),
            "use `--expert-source mapped` (read-only mappings of shard 0) instead of the ~50 GB resident copy".into(),
            "use `--kar-archive-file` (read-only file) instead of a sealed memfd on small hosts".into(),
            "lower --context-tokens (the pinned K/V image is sized by the serving context)".into(),
        ];
        if input.host.wsl {
            advice.push(wsl_advice().into());
        }
        if input.host.cgroup.as_ref().is_some_and(|c| c.limit.is_some()) {
            advice.push("raise the cgroup limit (memory.max / systemd MemoryMax=) of the service".into());
        }
        let mut numbers = vec![
            ("available".to_owned(), available),
            ("fixed host footprint".to_owned(), fixed_bytes),
        ];
        if kar_to_create > 0 {
            numbers.push(("sealed KAR memfd to create".to_owned(), kar_to_create));
        }
        numbers.push(("soft floor + reserve".to_owned(), required_after));
        numbers.push(("short by".to_owned(), required_after.saturating_add(needs).saturating_sub(available)));
        let refusal = Refusal {
            code: "host_ram",
            message: format!(
                "the fixed host footprint ({}) leaves {} of {} available, below the {} the runtime needs to stay out of swap and the OOM killer",
                gib(needs),
                after.map_or("nothing".to_owned(), gib),
                gib(available),
                gib(required_after)
            ),
            numbers,
            advice,
        };
        if policy.enforce {
            return Err(refusal);
        }
        notes.push(format!("ENFORCEMENT OFF: {refusal}"));
    }
    let after = after.unwrap_or(0);
    let mut elastic = after.saturating_sub(required_after);

    // 1. the resident complement (explicit, pinned at open)
    let mut complement = 0;
    if let Some(wish) = input.resident_complement {
        complement = wish.min(elastic);
        if complement < wish {
            notes.push(format!("resident complement clamped from {} to {} (elastic memory)", gib(wish), gib(complement)));
        }
        elastic -= complement;
    }
    // 2. the prefix cache, or the conversation checkpoints it replaces
    let (mut prefix_bytes, mut checkpoints, mut conversation_bytes) = (0, 0, 0);
    match input.prefix {
        CacheWish::Off => {
            let each = input.checkpoint_bytes.max(1);
            checkpoints = input.conversation_checkpoints.min(elastic / each);
            if checkpoints < input.conversation_checkpoints {
                notes.push(format!(
                    "conversation checkpoints reduced from {} to {checkpoints} ({} each, elastic memory {})",
                    input.conversation_checkpoints,
                    gib(input.checkpoint_bytes),
                    gib(elastic)
                ));
            }
            conversation_bytes = checkpoints * input.checkpoint_bytes;
        }
        CacheWish::Auto => {
            let share = (u128::from(elastic) * u128::from(policy.cache_share_percent.min(100)) / 100) as u64;
            let bytes = share.min(policy.prefix_cap) / MIB * MIB;
            if bytes < policy.min_useful_cache {
                notes.push(format!(
                    "prefix cache off: auto budget {} is below the useful minimum {}",
                    gib(bytes),
                    gib(policy.min_useful_cache)
                ));
            } else {
                prefix_bytes = bytes;
            }
        }
        CacheWish::Bytes(wish) => {
            prefix_bytes = wish.min(elastic) / MIB * MIB;
            if prefix_bytes < wish {
                notes.push(format!(
                    "prefix cache clamped from {} to {} (elastic memory {}); lower --prefix-cache-mib or free memory",
                    gib(wish),
                    gib(prefix_bytes),
                    gib(elastic)
                ));
            }
        }
    }
    Ok(Plan {
        available_before: Some(available),
        kar_to_create,
        fixed_bytes,
        fixed: input.fixed.clone(),
        available_after_fixed: Some(after),
        elastic: elastic + complement,
        resident_complement_bytes: complement,
        prefix_bytes,
        conversation_checkpoints: checkpoints,
        conversation_bytes,
        soft_floor: policy.soft_floor,
        hard_floor: policy.hard_floor,
        policy,
        blind: false,
        vram,
        notes,
    })
}

/// The `auto` prefix budget recomputed from the memory available when the stack opens (after the expert bank and the
/// other fixed items are really resident): the same rule as [`plan`] with `fixed = 0`.
pub fn auto_prefix_budget(available: Option<u64>, policy: &Policy, complement_pinned: u64) -> u64 {
    let Some(available) = available else { return 0 };
    let required = policy.soft_floor.saturating_add(policy.reserve);
    let elastic = available.saturating_sub(required).saturating_sub(complement_pinned.min(available));
    let share = (u128::from(elastic) * u128::from(policy.cache_share_percent.min(100)) / 100) as u64;
    let bytes = share.min(policy.prefix_cap) / MIB * MIB;
    if bytes < policy.min_useful_cache { 0 } else { bytes }
}

/// An explicit `--prefix-cache-mib N` at stack open: the wish, clamped to what the host has now, **never above the wish**.
/// Unlike [`auto_prefix_budget`] the result does not depend on how much memory is free beyond the wish: freeing RAM
/// elsewhere (a smaller archive copy, a smaller expert bank) cannot make the store bigger than the operator's number.
/// Returns the granted bytes and the elastic memory it was clamped against.
pub fn explicit_prefix_budget(wish: u64, available: Option<u64>, policy: &Policy, complement_pending: u64) -> (u64, u64) {
    let elastic = available.map_or(0, |a| a.saturating_sub(policy.soft_floor + policy.reserve).saturating_sub(complement_pending));
    (wish.min(elastic) / MIB * MIB, elastic)
}

#[cfg(test)]
mod tests {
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
        // the real Codex CRM session (e2e job 945): 14,064 MiB available at open. The old rule granted 7,476 MiB and the host sat at 7.4 GiB
        // available once the cache was full; the governor keeps soft floor + reserve (6 GiB) out and takes 75% of the rest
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
        // the 5090 at turn 5 today (MemAvailable 8.6 GiB after the stack opened is the PLAN's view of the open-time figure ~14 GiB)
        let before = 14_064 * MIB;
        // the sparse memfd frees ~36.6 GiB of shmem: MemAvailable at open rises by that much
        let after = before + 36_600 * MIB;
        let (granted_before, _) = explicit_prefix_budget(cap, Some(before), &p, 0);
        let (granted_after, elastic_after) = explicit_prefix_budget(cap, Some(after), &p, 0);
        assert_eq!(granted_before, cap - cap % MIB, "inside the cap today: the cap is the budget (auto would give {} MiB)", auto_prefix_budget(Some(before), &p, 0) >> 20);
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
}
