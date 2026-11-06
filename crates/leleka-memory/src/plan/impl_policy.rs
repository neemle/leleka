//! Moved out of the parent module by STRA-338: impl Policy, impl FixedItem, impl std_fmt_Display, impl std_error_Error, fn gib, fn check_vram ....

#[allow(unused_imports)]
use super::*;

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

/// The device check, run when the device is first visible: refuses when a measured fixed footprint does not fit in the free
/// VRAM, otherwise only notes a free VRAM below the declared budget. The note (if any) is returned.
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
        notes.push(
            "host memory telemetry is unavailable (MemAvailable): caches are off and the monitor sheds (fail closed)"
                .into(),
        );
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
        let mut numbers = vec![("available".to_owned(), available), ("fixed host footprint".to_owned(), fixed_bytes)];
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
            notes.push(format!(
                "resident complement clamped from {} to {} (elastic memory)",
                gib(wish),
                gib(complement)
            ));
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
