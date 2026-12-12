//! Plan policy defaults and errors: host-scaled floors, reserve and cache shares (Policy::for_host), the admit
//! floor, FixedItem constructor, the Refusal error type and its text, and the memory plan itself (plan, VRAM check).

use super::{
    CacheWish, FixedItem, GIB, KarForm, MIB, Plan, PlanInput, Policy, Refusal, Space, VramFacts, VramPlan, wsl_advice,
};

impl Policy {
    /// Below this much available memory a cache stops admitting new entries (before anything has to be shed):
    /// `soft_floor + reserve`.
    pub fn admit_floor(&self) -> u64 {
        self.soft_floor.saturating_add(self.reserve)
    }
    /// 4 GiB soft / 2 GiB hard floors (more on very large hosts), 75% of the elastic memory to an auto cache.
    pub fn for_host(mem_total: u64, laptop: bool) -> Self {
        Self {
            soft_floor: (4 * GIB).max(mem_total / 32 / MIB * MIB),
            hard_floor: (2 * GIB).max(mem_total / 64 / MIB * MIB),
            // 2 GiB: the first long request and the cache's own overhead grew the process by ~1 GiB beyond the plan in
            // the real Codex CRM session (job 945)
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

impl FixedItem {
    pub fn new(name: &str, bytes: u64, space: Space, formula: &str) -> Self {
        Self { name: name.to_owned(), bytes, space, formula: formula.to_owned() }
    }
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

/// The device does not have room for the measured fixed footprint.
fn vram_refusal(plan: &VramPlan, estimate: u64) -> Refusal {
    Refusal {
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
    }
}

/// The device check, run when the device is first visible: refuses when a measured fixed footprint does not fit in the
/// free VRAM, otherwise only notes a free VRAM below the declared budget. The note (if any) is returned.
pub fn check_vram(
    policy: &Policy,
    vram: VramFacts,
    budget: u64,
    fixed_estimate: Option<u64>,
) -> Result<(VramPlan, Option<String>), Refusal> {
    let plan = VramPlan { free: vram.free, total: vram.total, budget, headroom: policy.vram_headroom };
    if let Some(estimate) = fixed_estimate
        && plan.free < estimate.saturating_add(plan.headroom)
        && policy.enforce
    {
        return Err(vram_refusal(&plan, estimate));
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

/// What the host has and what the fixed items still take from it.
struct HostBudget {
    available: u64,
    fixed_bytes: u64,
    kar_to_create: u64,
    /// `soft_floor + reserve`: what must be left after the fixed footprint.
    required_after: u64,
}

impl HostBudget {
    fn needs(&self) -> u64 {
        self.fixed_bytes.saturating_add(self.kar_to_create)
    }
    /// Available memory after the fixed footprint; `None` when it does not even fit.
    fn after(&self) -> Option<u64> {
        self.available.checked_sub(self.needs())
    }
}

/// The plan of a host without memory telemetry: caches off, the monitor sheds (fail closed).
fn blind_plan(
    input: &PlanInput,
    kar_to_create: u64,
    fixed_bytes: u64,
    vram: Option<VramPlan>,
    notes: Vec<String>,
) -> Plan {
    let policy = input.policy;
    Plan {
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
    }
}

/// What the operator can change when the fixed footprint does not leave room.
fn host_ram_advice(input: &PlanInput) -> Vec<String> {
    let mut advice = vec![
        "free host memory (stop other processes; `free -g` and the MemAvailable line of /proc/meminfo)".into(),
        "use `--expert-source mapped` (read-only mappings of shard 0) instead of a RAM copy of the expert bank".into(),
        "use `--kar-archive-file` (read-only file) instead of a sealed memfd on small hosts".into(),
        "lower --context-tokens (the pinned K/V image is sized by the serving context)".into(),
    ];
    if input.host.wsl {
        advice.push(wsl_advice().into());
    }
    if input.host.cgroup.as_ref().is_some_and(|c| c.limit.is_some()) {
        advice.push("raise the cgroup limit (memory.max / systemd MemoryMax=) of the service".into());
    }
    advice
}

/// The fixed host footprint leaves less than `soft_floor + reserve`.
fn host_ram_refusal(input: &PlanInput, hb: &HostBudget) -> Refusal {
    let (needs, available) = (hb.needs(), hb.available);
    let mut numbers = vec![("available".to_owned(), available), ("fixed host footprint".to_owned(), hb.fixed_bytes)];
    if hb.kar_to_create > 0 {
        numbers.push(("sealed KAR memfd to create".to_owned(), hb.kar_to_create));
    }
    numbers.push(("soft floor + reserve".to_owned(), hb.required_after));
    numbers.push(("short by".to_owned(), hb.required_after.saturating_add(needs).saturating_sub(available)));
    Refusal {
        code: "host_ram",
        message: format!(
            "the fixed host footprint ({}) leaves {} of {} available, below the {} the runtime needs to stay out of \
             swap and the OOM killer",
            gib(needs),
            hb.after().map_or("nothing".to_owned(), gib),
            gib(available),
            gib(hb.required_after)
        ),
        numbers,
        advice: host_ram_advice(input),
    }
}

/// The explicit resident complement (pinned at open), clamped to the elastic memory.
fn size_complement(input: &PlanInput, elastic: u64, notes: &mut Vec<String>) -> u64 {
    let Some(wish) = input.resident_complement else {
        return 0;
    };
    let complement = wish.min(elastic);
    if complement < wish {
        notes.push(format!("resident complement clamped from {} to {} (elastic memory)", gib(wish), gib(complement)));
    }
    complement
}

/// Conversation checkpoints, the replacement of a prefix cache that is off: how many fit.
fn size_checkpoints(input: &PlanInput, elastic: u64, notes: &mut Vec<String>) -> u64 {
    let each = input.checkpoint_bytes.max(1);
    let checkpoints = input.conversation_checkpoints.min(elastic / each);
    if checkpoints < input.conversation_checkpoints {
        notes.push(format!(
            "conversation checkpoints reduced from {} to {checkpoints} ({} each, elastic memory {})",
            input.conversation_checkpoints,
            gib(input.checkpoint_bytes),
            gib(elastic)
        ));
    }
    checkpoints
}

/// An `auto` prefix cache: a share of the elastic memory, capped, or off when below the useful minimum.
fn size_auto_prefix(policy: &Policy, elastic: u64, notes: &mut Vec<String>) -> u64 {
    let share = (u128::from(elastic) * u128::from(policy.cache_share_percent.min(100)) / 100) as u64;
    let bytes = share.min(policy.prefix_cap) / MIB * MIB;
    if bytes < policy.min_useful_cache {
        notes.push(format!(
            "prefix cache off: auto budget {} is below the useful minimum {}",
            gib(bytes),
            gib(policy.min_useful_cache)
        ));
        return 0;
    }
    bytes
}

/// An explicit prefix cache budget, clamped to the elastic memory.
fn size_wished_prefix(wish: u64, elastic: u64, notes: &mut Vec<String>) -> u64 {
    let bytes = wish.min(elastic) / MIB * MIB;
    if bytes < wish {
        notes.push(format!(
            "prefix cache clamped from {} to {} (elastic memory {}); lower --prefix-cache-mib or free memory",
            gib(wish),
            gib(bytes),
            gib(elastic)
        ));
    }
    bytes
}

/// The device plan of a host that reports free VRAM (refuses when the fixed footprint cannot fit).
fn plan_vram(input: &PlanInput, notes: &mut Vec<String>) -> Result<Option<VramPlan>, Refusal> {
    let Some(v) = input.vram else {
        return Ok(None);
    };
    let (plan, note) = check_vram(&input.policy, v, input.vram_budget, input.vram_fixed_estimate)?;
    notes.extend(note);
    Ok(Some(plan))
}

const BLIND_NOTE: &str =
    "host memory telemetry is unavailable (MemAvailable): caches are off and the monitor sheds (fail closed)";

/// Refuse when the fixed footprint leaves too little, unless enforcement is off (then say so in the notes).
fn check_enforced(input: &PlanInput, hb: &HostBudget, notes: &mut Vec<String>) -> Result<(), Refusal> {
    let refusal = host_ram_refusal(input, hb);
    if input.policy.enforce {
        return Err(refusal);
    }
    notes.push(format!("ENFORCEMENT OFF: {refusal}"));
    Ok(())
}

/// How the elastic memory was divided between the caches.
struct Caches {
    complement: u64,
    /// What is left of the elastic memory after the complement.
    elastic: u64,
    prefix_bytes: u64,
    checkpoints: u64,
    conversation_bytes: u64,
}

fn size_caches(input: &PlanInput, elastic: u64, notes: &mut Vec<String>) -> Caches {
    // 1. the resident complement (explicit, pinned at open)
    let complement = size_complement(input, elastic, notes);
    let elastic = elastic - complement;
    let mut caches = Caches { complement, elastic, prefix_bytes: 0, checkpoints: 0, conversation_bytes: 0 };
    // 2. the prefix cache, or the conversation checkpoints it replaces
    match input.prefix {
        CacheWish::Off => {
            caches.checkpoints = size_checkpoints(input, elastic, notes);
            caches.conversation_bytes = caches.checkpoints * input.checkpoint_bytes;
        }
        CacheWish::Auto => caches.prefix_bytes = size_auto_prefix(&input.policy, elastic, notes),
        CacheWish::Bytes(wish) => caches.prefix_bytes = size_wished_prefix(wish, elastic, notes),
    }
    caches
}

/// Host bytes of the fixed items the runtime has yet to allocate.
fn fixed_host_bytes(input: &PlanInput) -> u64 {
    input.fixed.iter().filter(|i| i.space.is_host()).map(|i| i.bytes).sum()
}

/// The sealed memfd this process still has to create (an inherited one is already out of `MemAvailable`).
fn kar_bytes_to_create(input: &PlanInput) -> u64 {
    match input.kar {
        KarForm::MemfdToCreate { bytes } => bytes,
        KarForm::MemfdInherited { .. } | KarForm::File { .. } => 0,
    }
}

/// The budget. Pure: no file system, no clock.
pub fn plan(input: &PlanInput) -> Result<Plan, Refusal> {
    let mut notes: Vec<String> = Vec::new();
    let (fixed_bytes, kar_to_create) = (fixed_host_bytes(input), kar_bytes_to_create(input));
    let vram = plan_vram(input, &mut notes)?;
    let Some(available) = input.host.effective_available() else {
        notes.push(BLIND_NOTE.into());
        return Ok(blind_plan(input, kar_to_create, fixed_bytes, vram, notes));
    };
    let required_after = input.policy.soft_floor.saturating_add(input.policy.reserve);
    let hb = HostBudget { available, fixed_bytes, kar_to_create, required_after };
    let after = hb.after();
    if after.is_none_or(|r| r < required_after) {
        check_enforced(input, &hb, &mut notes)?;
    }
    let after = after.unwrap_or(0);
    let c = size_caches(input, after.saturating_sub(required_after), &mut notes);
    Ok(Plan {
        available_before: Some(available),
        available_after_fixed: Some(after),
        elastic: c.elastic + c.complement,
        resident_complement_bytes: c.complement,
        prefix_bytes: c.prefix_bytes,
        conversation_checkpoints: c.checkpoints,
        conversation_bytes: c.conversation_bytes,
        blind: false,
        ..blind_plan(input, kar_to_create, fixed_bytes, vram, notes)
    })
}
