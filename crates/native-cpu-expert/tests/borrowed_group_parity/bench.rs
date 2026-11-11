//! The model-free cost benchmark of both group paths, run by the ignored test `group_path_cost`.

use super::*;
use std::time::Instant;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The shape of the benchmark: workers and per-group rows, CPU share and rounds.
struct Cfg {
    workers: i32,
    rows: usize,
    share: usize,
    rounds: usize,
}

/// The tokens of a group and its planned experts.
type Group = (Vec<f32>, Vec<Job>);

fn make_groups(rng: &mut Rng, bank: &[Expert], cfg: &Cfg) -> Vec<Group> {
    (0..48 * cfg.rounds)
        .map(|_| {
            let (ids, include) = route(rng, cfg.rows, bank.len(), cfg.share);
            ((0..cfg.rows * H).map(|_| rng.unit()).collect(), plan(&ids, &include))
        })
        .collect()
}

/// Milliseconds one arm needs for every group.
fn time_arm(arm: &str, pools: &mut Pools, base: Work, groups: &[Group], out: &mut [f32]) -> f64 {
    let started = Instant::now();
    for (tokens, jobs) in groups {
        let w = Work { tokens, jobs, ..base };
        match arm {
            "borrowed" => borrowed_path(&mut pools.direct, &w, out),
            "owned" => owned_path(&mut pools.owned, &w, out),
            _ => owned_path_with_source_copy(&mut pools.owned, &w, out),
        }
    }
    started.elapsed().as_secs_f64() * 1e3
}

/// One result line: `per_group` experts per group, `(ms, gb)` the time of the arm and the expert bytes it moved.
fn report(arm: &str, cfg: &Cfg, per_group: f64, (ms, gb): (f64, f64)) {
    let (workers, rows, share, rounds) = (cfg.workers, cfg.rows, cfg.share, cfg.rounds);
    eprintln!(
        "BENCH {arm:>18}: workers={workers} rows={rows} share={share}% {:.2} experts/group, {:.2} ms/round (48 \
        groups), {:.1} GB/s of expert bytes",
        per_group,
        ms / rounds as f64,
        gb / (ms / 1e3)
    );
}

pub(super) fn run() {
    let workers = env("BENCH_WORKERS", 15) as i32;
    let cfg = Cfg { workers, rows: env("GROUP_ROWS", 4), share: env("GROUP_SHARE", 50), rounds: env("ROUNDS", 5) };
    let (gu, down) = (GateUpFormat::Iq3S, DownFormat::Iq4Nl);
    let mut rng = Rng(42);
    let bank = bank(&mut rng, gu, down, env("BANK_EXPERTS", 256));
    let mut pools = Pools {
        owned: CpuPool::new(workers).expect("owned pool"),
        direct: DirectCpuPool::new(workers).expect("direct pool"),
    };
    let groups = make_groups(&mut rng, &bank, &cfg);
    let experts: usize = groups.iter().map(|(_, j)| j.len()).sum();
    let mut out = vec![0.0f32; cfg.rows * TOP_K * H];
    let base = Work { gu, down, bank: &bank, tokens: &[], jobs: &[] };
    let gb = experts as f64 * (bank[0].gate.len() * 2 + bank[0].down.len()) as f64 / 1e9;
    for arm in ["owned+source-copy", "owned", "borrowed", "owned+source-copy", "owned", "borrowed"] {
        let ms = time_arm(arm, &mut pools, base, &groups, &mut out);
        report(arm, &cfg, experts as f64 / groups.len() as f64, (ms, gb));
    }
}
