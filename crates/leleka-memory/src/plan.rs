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
mod tests;
