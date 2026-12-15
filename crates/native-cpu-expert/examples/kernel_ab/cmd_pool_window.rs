//! `kernel_ab pool-window` (test tooling): the real pool (`DirectCpuPool`, all its workers) on one verified case's
//! expert bytes replicated into a large role-major bank (gate, up and down in three separate arenas, like the GGUF
//! tensors), one `compute_group` per layer window of `k` experts. HOT windows reuse the same `k` experts (their rows
//! stay in the cores' caches: the compute cost of the pool); COLD windows pick `k` distinct random experts of the bank
//! (4 GiB and more, far over every cache: the memory cost). With `LELEKA_POOL_TIMING=layers` the per-phase task times
//! of the pool are printed as well.
//!
//!   kernel_ab pool-window --run-dir D --case ID [--workers 15] [--bank-experts 2048] [--ks 1,2,3,4] [--windows 400]
//!                         [--seed S]

#[allow(unused_imports)]
use super::*;
use leleka_native_cpu_expert::PhaseTrace;

const WARM_UP: usize = 20;

struct WindowArgs {
    dir: PathBuf,
    case: String,
    workers: i32,
    bank: usize,
    ks: Vec<usize>,
    windows: usize,
    seed: u64,
}

fn parse_window_args(args: &[String]) -> Result<WindowArgs, String> {
    let known = ["run-dir", "case", "workers", "bank-experts", "ks", "windows", "seed"];
    let f = Flags::parse(args, &known)?;
    let ks = f.get("ks").unwrap_or("1,2,3,4").split(',').map(|s| s.parse::<usize>().map_err(|e| e.to_string()));
    Ok(WindowArgs {
        dir: PathBuf::from(f.req("run-dir")?),
        case: f.req("case")?.to_owned(),
        workers: f.number("workers")?.unwrap_or(15),
        bank: f.number("bank-experts")?.unwrap_or(2048),
        ks: ks.collect::<Result<Vec<_>, _>>()?,
        windows: f.number("windows")?.unwrap_or(400),
        seed: f.number("seed")?.unwrap_or(1),
    })
}

/// The case's gate, up and down matrices copied `n` times into three arenas.
struct Bank {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    sizes: (usize, usize, usize),
}

impl Bank {
    fn new(case: &CaseIn, n: usize) -> Self {
        let rep = |one: &[u8]| {
            let mut v = Vec::with_capacity(one.len() * n);
            for _ in 0..n {
                v.extend_from_slice(one);
            }
            v
        };
        let sizes = (case.gate().len(), case.up().len(), case.down().len());
        Self { gate: rep(case.gate()), up: rep(case.up()), down: rep(case.down()), sizes }
    }
    fn expert<'a>(&'a self, e: usize, pairs: &'a [(usize, usize)]) -> BorrowedExpert<'a> {
        let (g, u, d) = self.sizes;
        BorrowedExpert {
            gate: &self.gate[e * g..(e + 1) * g],
            up: &self.up[e * u..(e + 1) * u],
            down: &self.down[e * d..(e + 1) * d],
            pairs,
        }
    }
}

/// What one window cost: the caller's wall time and the pool's phase traces (empty unless traced).
struct Sample {
    wall_us: f64,
    phases: Vec<PhaseTrace>,
}

struct Runner<'a> {
    pool: DirectCpuPool,
    gu: GateUpFormat,
    down: DownFormat,
    tokens: &'a [f32],
    rows: usize,
}

impl Runner<'_> {
    fn window(&mut self, bank: &Bank, ids: &[usize]) -> Result<Sample, String> {
        let rows = self.rows;
        let pair_list = |s: usize| (0..rows).map(|t| (t, s)).collect::<Vec<_>>();
        let pairs: Vec<Vec<(usize, usize)>> = (0..ids.len()).map(pair_list).collect();
        let experts: Vec<BorrowedExpert> = ids.iter().zip(&pairs).map(|(&e, p)| bank.expert(e, p)).collect();
        let group = BorrowedGroup { tokens: self.tokens, experts: &experts, stride: ids.len() };
        let mut out = vec![0.0f32; self.rows * ids.len() * H];
        let t0 = mono_ns();
        self.pool.compute_group(self.gu, self.down, &group, &mut out).map_err(|e| format!("compute_group: {e:?}"))?;
        let wall_us = (mono_ns() - t0) as f64 / 1e3;
        Ok(Sample { wall_us, phases: self.pool.take_trace() })
    }
}

/// `k` distinct experts of `n`, by a xorshift stream.
fn pick(state: &mut u64, k: usize, n: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = Vec::new();
    while ids.len() < k {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let e = (*state % n as u64) as usize;
        if !ids.contains(&e) {
            ids.push(e);
        }
    }
    ids
}

fn phase_values(samples: &[Sample], mode: u32, f: impl Fn(&PhaseTrace) -> f64) -> Vec<f64> {
    samples.iter().flat_map(|s| s.phases.iter().filter(|p| p.mode == mode).map(&f)).collect()
}

fn spread(v: &[f64]) -> String {
    format!("{:6.1} {:6.1} {:6.1}", median_of(v), percentile_of(v, 0.75), percentile_of(v, 0.9))
}

fn task_p50(p: &PhaseTrace) -> f64 {
    let t: Vec<f64> = p.task_ns.iter().map(|&n| f64::from(n) / 1e3).collect();
    median_of(&t)
}

fn report(regime: &str, k: usize, samples: &[Sample]) {
    let wall: Vec<f64> = samples.iter().map(|s| s.wall_us).collect();
    println!("pool-window {regime} k={k} n={} wall_us p50/p75/p90 {}", samples.len(), spread(&wall));
    if samples.iter().all(|s| s.phases.is_empty()) {
        return;
    }
    for (mode, name) in [(5, "m5 gate/up"), (6, "m6 down")] {
        let w = phase_values(samples, mode, |p| p.wall_ns as f64 / 1e3);
        let task = phase_values(samples, mode, task_p50);
        println!("    {name}: wall_us p50/p75/p90 {} | task_us p50 {:.1}", spread(&w), median_of(&task));
    }
}

fn run_k(r: &mut Runner, bank: &Bank, a: &WindowArgs, k: usize) -> Result<(), String> {
    let hot_ids: Vec<usize> = (0..k).collect();
    let mut state = a.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for (regime, cold) in [("HOT ", false), ("COLD", true)] {
        let mut samples = Vec::new();
        for i in 0..WARM_UP + a.windows {
            let ids = if cold { pick(&mut state, k, a.bank) } else { hot_ids.clone() };
            let s = r.window(bank, &ids)?;
            if i >= WARM_UP {
                samples.push(s);
            }
        }
        report(regime, k, &samples);
    }
    Ok(())
}

/// `kernel_ab pool-window ...`
pub(super) fn cmd_pool_window(args: &[String]) -> Result<ExitCode, String> {
    let a = parse_window_args(args)?;
    let (_, _, cases, _) = read_manifest(&a.dir).map_err(|e| e.to_string())?;
    let entry =
        cases.iter().find(|c| c.id == a.case).ok_or_else(|| format!("case {} is not in the manifest", a.case))?;
    let case = read_case_in(&a.dir, entry).map_err(|e| e.to_string())?;
    let (gu, down) =
        (gate_up_row(case.header.gu).ok_or("gate/up type")?.1, down_row(case.header.down).ok_or("down type")?.1);
    let bank = Bank::new(&case, a.bank);
    let pool = DirectCpuPool::new(a.workers).map_err(|e| format!("DirectCpuPool::new: {e:?}"))?;
    println!("pool-window case={} workers={} bank={} experts ({} MiB)", a.case, pool.workers(), a.bank, {
        a.bank * (bank.sizes.0 + bank.sizes.1 + bank.sizes.2) >> 20
    });
    let tokens = case.input();
    let mut runner = Runner { pool, gu, down, tokens: &tokens, rows: case.header.rows };
    for &k in &a.ks {
        run_k(&mut runner, &bank, &a, k)?;
    }
    Ok(ExitCode::SUCCESS)
}
