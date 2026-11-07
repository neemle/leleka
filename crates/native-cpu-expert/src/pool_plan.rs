//! How many CPU expert workers to start by default (docs/upstream-port-plan.md row 2.3; upstream `pool_plan.hpp`,
//! commit `5ece068f`).
//!
//! Pure arithmetic on a CPU description, unit tested on mock CPUs. The plan is opt-in (`LELEKA_CPU_POOL_PLAN=on`): the
//! default of the stack stays the Original's 15 until the plan has a paired A/B on the machine it changes. On the
//! 16-core 9950X3D of the server the plan gives 15 as well.
//!
//! Why a plan and not "every physical core but the host's": the workers of the pool spin while they wait, so a worker
//! without a core of its own takes cycles from one that has one (a bigger count is slower, not just useless); the
//! kernel is DRAM-bound, past the width of the memory system more cores add nothing and the barrier at the end of
//! every layer waits for more threads; a container limited by a CFS quota still shows every core of the machine. The
//! pool refuses more than 15 workers (`NativePool::new`), so the count handed to the pool is also capped at
//! [`POOL_MAX_WORKERS`].

/// The pool's own ceiling (`NativePool::new` refuses more).
pub const POOL_MAX_WORKERS: usize = 15;
/// Upstream measured cap of a default count (`kPoolWorkersCap`); above the ceiling of the pool here, kept so the
/// mock-CPU tests match upstream.
pub const WORKERS_CAP: usize = 32;
/// A CPU with at least this many workers keeps [`RESERVE`] cores free for the engine's other threads.
pub const RESERVE_FROM: usize = 16;
pub const RESERVE: usize = 1;

/// A CPU as the plan sees it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoolPlanInput {
    /// Logical processors this process may run on.
    pub logical: usize,
    /// Physical cores this process may use per CPU package, the package of the host thread first (its own core is
    /// counted); empty = unknown.
    pub cores_per_package: Vec<usize>,
    /// CPUs a container quota allows (cgroup `cpu.max`); 0 = no quota.
    pub cpu_quota: f64,
    /// Physical performance / efficiency cores of a hybrid CPU (0, 0 on an ordinary one).
    pub p_cores: usize,
    pub e_cores: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolPlan {
    /// The default number of pool workers (the host thread works beside them).
    pub workers: usize,
    /// Physical cores counted (all packages) and those of the host's package.
    pub cores: usize,
    pub cores_local: usize,
    pub packages: usize,
    pub topology_known: bool,
    /// What bounded the count (for the start-up line).
    pub limit: &'static str,
}

/// The core layout the plan counts: physical cores (all packages and the host package), packages, and whether the OS
/// said which logical processors share a core.
struct Layout {
    cores: usize,
    local: usize,
    packages: usize,
    known: bool,
}

/// The worker count so far and what bounded it (for the start-up line).
#[derive(Clone, Copy)]
struct Bound {
    n: usize,
    limit: &'static str,
}

impl Bound {
    /// The bound lowered to `candidate` (named `limit`) when that is below the count so far, else unchanged.
    fn lowered_to(self, candidate: usize, limit: &'static str) -> Self {
        if candidate < self.n { Self { n: candidate, limit } } else { self }
    }
}

fn read_layout(input: &PoolPlanInput) -> Layout {
    let cores: usize = input.cores_per_package.iter().sum();
    let local = input.cores_per_package.first().copied().unwrap_or(0);
    let packages = input.cores_per_package.len().max(1);
    let known = !input.cores_per_package.is_empty() && cores > 0;
    if known {
        return Layout { cores, local, packages, known };
    }
    // The OS did not say which logical processors share a core: counting every one as a core is what put a 256-thread
    // machine at 255 workers.
    let cores = if input.logical >= 16 { input.logical / 2 } else { input.logical };
    Layout { cores, local: cores, packages, known }
}

/// Every physical core but the host first (the host thread has the first core), bounded by the socket of the host.
fn host_bound(layout: &Layout) -> Bound {
    let n = layout.local.saturating_sub(1).max(1);
    let limit = if !layout.known {
        "half the logical processors (the OS gave no core layout)"
    } else if layout.packages > 1 {
        "the host's CPU socket"
    } else {
        "every physical core but the host's"
    };
    Bound { n, limit }
}

/// A CPU with at least `RESERVE_FROM` workers keeps `RESERVE` cores free for the other threads of the engine.
fn keep_cores_free(bound: Bound, layout: &Layout) -> Bound {
    if bound.n < RESERVE_FROM {
        return bound;
    }
    let limit = if layout.known && layout.packages == 1 { "physical cores, one kept free" } else { bound.limit };
    Bound { n: bound.n - RESERVE, limit }
}

/// A hybrid CPU with more E-cores than P-cores: the P-cores but the host's plus half of the E-cores.
fn hybrid_workers(input: &PoolPlanInput) -> Option<usize> {
    (input.p_cores > 0 && input.e_cores > input.p_cores).then(|| (input.p_cores - 1 + input.e_cores / 2).max(1))
}

/// The CPUs a container quota allows, less the host, at least one.
fn quota_workers(input: &PoolPlanInput) -> Option<usize> {
    (input.cpu_quota > 0.0).then(|| ((input.cpu_quota as usize).saturating_sub(1)).max(1))
}

pub fn plan_pool_workers(input: &PoolPlanInput) -> PoolPlan {
    let layout = read_layout(input);
    let bound = keep_cores_free(host_bound(&layout), &layout);
    let bound = hybrid_workers(input)
        .map_or(bound, |h| bound.lowered_to(h, "the performance cores and half of the efficiency cores"));
    let bound = quota_workers(input).map_or(bound, |q| bound.lowered_to(q, "the container's CPU quota"));
    let bound = bound.lowered_to(WORKERS_CAP, "the measured cap");
    PoolPlan {
        workers: bound.n.max(1),
        cores: layout.cores,
        cores_local: layout.local,
        packages: layout.packages,
        topology_known: layout.known,
        limit: bound.limit,
    }
}

/// The CPU this process runs on, as far as this build can read it.
pub fn detect_input() -> PoolPlanInput {
    let cores = super::rust_platform::cores(false).len();
    let logical = std::thread::available_parallelism().map_or(cores, |n| n.get());
    let topology = super::rust_topology::detect_cpu_topology(false, super::rust_topology::PoolAffinity::All);
    PoolPlanInput {
        logical,
        cores_per_package: if cores > 0 { vec![cores] } else { Vec::new() },
        cpu_quota: cgroup_quota(),
        p_cores: if topology.is_hybrid { topology.p_cores } else { 0 },
        e_cores: if topology.is_hybrid { topology.e_cores } else { 0 },
    }
}

/// cgroup v2 `cpu.max` ("max 100000" or "400000 100000"): the CPUs it allows, 0 when unlimited or unreadable.
fn cgroup_quota() -> f64 {
    let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") else { return 0.0 };
    parse_cpu_max(&text)
}

fn parse_cpu_max(text: &str) -> f64 {
    let mut fields = text.split_whitespace();
    match (fields.next().and_then(|q| q.parse::<f64>().ok()), fields.next().and_then(|p| p.parse::<f64>().ok())) {
        (Some(quota), Some(period)) if quota > 0.0 && period > 0.0 => quota / period,
        _ => 0.0,
    }
}

/// The plan's worker count for this machine, within the pool's ceiling.
pub fn default_workers() -> i32 {
    plan_pool_workers(&detect_input()).workers.min(POOL_MAX_WORKERS) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(logical: usize, per_package: &[usize]) -> PoolPlanInput {
        PoolPlanInput { logical, cores_per_package: per_package.to_vec(), ..PoolPlanInput::default() }
    }
    fn workers(input: &PoolPlanInput) -> usize {
        plan_pool_workers(input).workers
    }

    #[test]
    fn small_cpus_use_every_physical_core_but_the_hosts_and_never_zero() {
        assert_eq!(workers(&cpu(16, &[8])), 7, "8c/16t: never the SMT siblings (the i9-11900H laptop)");
        assert_eq!(workers(&cpu(12, &[6])), 5);
        assert_eq!(workers(&cpu(4, &[4])), 3);
        assert_eq!(workers(&cpu(1, &[1])), 1);
        assert_eq!(workers(&cpu(2, &[2])), 1);
    }

    #[test]
    fn the_16_core_server_cpu_gets_15_like_the_stacks_constant() {
        let plan = plan_pool_workers(&cpu(32, &[16]));
        assert_eq!(plan.workers, 15, "9950X3D: 16 cores - the host's; 15 < RESERVE_FROM so no core is held back");
        assert_eq!((plan.cores, plan.packages, plan.topology_known), (16, 1, true));
    }

    #[test]
    fn big_cpus_keep_a_core_free_and_stop_at_the_cap() {
        assert_eq!(workers(&cpu(40, &[20])), 18);
        assert_eq!(workers(&cpu(128, &[64])), WORKERS_CAP);
        let two = cpu(256, &[64, 64]);
        assert_eq!(workers(&two), WORKERS_CAP);
        assert_eq!((plan_pool_workers(&two).packages, plan_pool_workers(&two).cores), (2, 128));
        assert_eq!(
            workers(&cpu(80, &[20, 20])),
            18,
            "2x20 cores: the host's socket only, minus the host and the reserve"
        );
        assert_eq!(workers(&cpu(48, &[6, 18])), 5, "a smaller host socket decides");
    }

    #[test]
    fn an_unknown_layout_never_counts_every_logical_processor_as_a_core() {
        let unknown = cpu(256, &[]);
        assert!(!plan_pool_workers(&unknown).topology_known);
        assert_eq!(workers(&unknown), WORKERS_CAP);
        assert_eq!(workers(&cpu(8, &[])), 7);
    }

    #[test]
    fn hybrid_cpus_with_more_e_cores_than_p_cores_use_the_p_cores_and_half_the_e_cores() {
        let hybrid = |logical, cores, p, e| PoolPlanInput { p_cores: p, e_cores: e, ..cpu(logical, &[cores]) };
        assert_eq!(workers(&hybrid(20, 20, 8, 12)), 13);
        assert_eq!(workers(&hybrid(32, 24, 8, 16)), 15);
        assert_eq!(workers(&hybrid(24, 16, 8, 8)), 15, "not more E-cores than P-cores: every core but the host's");
        assert_eq!(workers(&hybrid(16, 16, 6, 10)), 10);
    }

    #[test]
    fn a_container_quota_bounds_the_count() {
        let quota = |cpus| PoolPlanInput { cpu_quota: cpus, ..cpu(128, &[64]) };
        assert_eq!(workers(&quota(4.0)), 3);
        assert_eq!(workers(&quota(200.0)), WORKERS_CAP);
        assert_eq!(parse_cpu_max("400000 100000\n"), 4.0);
        assert_eq!(parse_cpu_max("max 100000\n"), 0.0);
        assert_eq!(parse_cpu_max(""), 0.0);
    }

    #[test]
    fn the_count_handed_to_the_pool_stays_within_its_ceiling() {
        let workers = default_workers();
        assert!((1..=POOL_MAX_WORKERS as i32).contains(&workers), "{workers}");
        eprintln!("default_workers on this machine: {workers} ({:?})", plan_pool_workers(&detect_input()));
    }
}
