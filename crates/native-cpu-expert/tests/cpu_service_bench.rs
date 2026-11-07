//! Model-free timing of the serve path's CPU expert dispatch (`DirectCpuPool::compute_group`, the call one
//! verify-window layer makes): IQ3_S gate/up and IQ4_NL down experts of the Flash-Next shape (H 2560, FF 640) with
//! random valid blocks, cycled over EXPERTS distinct experts (default 256, ~600 MB, past every L3) so every
//! call reads its weights from DRAM as the decode does. Prints microseconds per call and, with
//! LELEKA_POOL_TIMING=1, the host's stage split (see `POOL_TIMING_NAMES`).
//!
//!   BENCH_WORKERS (default 15)  BENCH_EXPERTS (default 256)  BENCH_CALLS (default 2000)
//!   LELEKA_POOL_TIMING=1 cargo test --release -p leleka-native-cpu-expert --test cpu_service_bench -- --ignored
//!   --nocapture
use leleka_native_cpu_expert::{
    BorrowedExpert, BorrowedGroup, DirectCpuPool, DownFormat, GateUpFormat, POOL_TIMING_NAMES,
};

const H: usize = 2560;
const FF: usize = 640;
const TOP_K: usize = 10;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Random blocks of `block` bytes with a finite FP16 scale of 2^-12..2^-9 in the first two bytes.
fn blocks(rng: &mut Rng, count: usize, block: usize) -> Vec<u8> {
    let mut v = vec![0u8; count * block];
    for chunk in v.chunks_exact_mut(8) {
        chunk.copy_from_slice(&rng.next().to_le_bytes());
    }
    for b in v.chunks_exact_mut(block) {
        let e = 3 + (rng.next() % 4) as u16;
        let m = (rng.next() & 0x3ff) as u16;
        b[..2].copy_from_slice(&((e << 10) | m).to_le_bytes());
    }
    v
}

struct Expert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

/// The pool, the expert bank (cycled over, so every call reads cold weights) and the buffers of the benchmark.
struct Bench {
    pool: DirectCpuPool,
    experts: Vec<Expert>,
    tokens: Vec<f32>,
    out: Vec<f32>,
    calls: usize,
}

/// (label, rows in the window, per expert: the token rows it serves)
type Shape<'a> = (&'a str, usize, &'a [&'a [usize]]);

/// The scan written with an early-exit branch per block (main).
fn scan_early_exit(m: &[u8], block: usize) -> bool {
    for b in m.chunks_exact(block) {
        if u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00 {
            return true;
        }
    }
    false
}

/// The scan written branch-free.
fn scan_branch_free(m: &[u8], block: usize) -> bool {
    let mut acc = 0u32;
    for b in m.chunks_exact(block) {
        acc |= u32::from(u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00);
    }
    acc != 0
}

/// The single-threaded admission scan of an expert: every block's FP16 scale, as `encoded_finite::validate_row`.
fn scan_expert(x: &Expert, branch_free: bool) -> bool {
    let mut bad = false;
    for (m, block) in [(&x.gate, 110usize), (&x.up, 110), (&x.down, 18)] {
        bad |= if branch_free { scan_branch_free(m, block) } else { scan_early_exit(m, block) };
    }
    bad
}

impl Bench {
    /// One window: `members.len()` experts, each serving the listed token rows.
    fn shape_call(&mut self, (rows, members): (usize, &[&[usize]]), next: &mut usize) {
        let pairs: Vec<Vec<(usize, usize)>> =
            members.iter().enumerate().map(|(slot, toks)| toks.iter().map(|&t| (t, slot)).collect()).collect();
        let group_experts: Vec<BorrowedExpert<'_>> = pairs
            .iter()
            .map(|p| {
                let x = &self.experts[*next % self.experts.len()];
                *next += 1;
                BorrowedExpert { gate: &x.gate, up: &x.up, down: &x.down, pairs: p }
            })
            .collect();
        let group = BorrowedGroup { tokens: &self.tokens[..rows * H], experts: &group_experts, stride: TOP_K };
        self.pool
            .compute_group(GateUpFormat::Iq3S, DownFormat::Iq4Nl, &group, &mut self.out[..rows * TOP_K * H])
            .expect("compute_group");
    }

    /// The result line of one shape: microseconds per call and per expert, GB/s, and the host's stage split.
    fn shape_line(&mut self, pass: usize, label: &str, (n_members, us): (usize, f64)) -> String {
        let n = n_members as f64;
        let mut line = format!(
            "pass {pass} {label}: {us:.1} us per call, {:.1} us per expert, {:.1} GB/s",
            us / n,
            n * 2.33e6 / us / 1e3
        );
        if let Some(t) = self.pool.take_timing() {
            line.push_str(" |");
            for (name, ms) in POOL_TIMING_NAMES.iter().zip(t) {
                line.push_str(&format!(" {}={:.1}", name.trim_start_matches("cpu.t."), ms * 1e3 / self.calls as f64));
            }
        }
        line
    }

    fn run_shape(&mut self, pass: usize, (label, rows, members): Shape) {
        let mut next = 0usize;
        let _ = self.pool.take_timing();
        let start = std::time::Instant::now();
        for _ in 0..self.calls {
            self.shape_call((rows, members), &mut next);
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / self.calls as f64;
        let line = self.shape_line(pass, label, (members.len(), us));
        eprintln!("{line}");
    }

    /// First use of an expert in the serve path: the single-threaded admission scan then the compute.
    fn first_use(&mut self, pass: usize, branch_free: bool) {
        let mut next = 0usize;
        let pairs = [(0usize, 0usize)];
        let start = std::time::Instant::now();
        let mut t_scan = 0.0f64;
        for _ in 0..self.calls {
            let x = &self.experts[next % self.experts.len()];
            next += 1;
            let t1 = std::time::Instant::now();
            assert!(!std::hint::black_box(scan_expert(x, branch_free)));
            t_scan += t1.elapsed().as_secs_f64();
            let e = [BorrowedExpert { gate: &x.gate, up: &x.up, down: &x.down, pairs: &pairs }];
            let group = BorrowedGroup { tokens: &self.tokens[..H], experts: &e, stride: TOP_K };
            self.pool
                .compute_group(GateUpFormat::Iq3S, DownFormat::Iq4Nl, &group, &mut self.out[..TOP_K * H])
                .expect("compute_group");
        }
        let _ = self.pool.take_timing();
        eprintln!(
            "pass {pass} first use, branch_free={branch_free}: {:.1} us per expert (scan {:.1}, compute the rest)",
            start.elapsed().as_secs_f64() * 1e6 / self.calls as f64,
            t_scan * 1e6 / self.calls as f64
        );
    }
}

fn make_experts(rng: &mut Rng, count: usize) -> Vec<Expert> {
    (0..count)
        .map(|_| Expert {
            gate: blocks(rng, FF * H / 256, 110),
            up: blocks(rng, FF * H / 256, 110),
            down: blocks(rng, H * FF / 32, 18),
        })
        .collect()
}

/// The pool, or None (with a note) where it does not start.
fn open_pool(workers: i32) -> Option<DirectCpuPool> {
    match DirectCpuPool::new(workers) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("SKIP: pool did not start ({e:?})");
            None
        }
    }
}

fn shapes() -> [Shape<'static>; 5] {
    [
        ("1 expert x 1 token", 1, &[&[0]]),
        ("2 experts x 1 token", 2, &[&[0], &[1]]),
        ("3 experts x 1 token", 3, &[&[0], &[1], &[2]]),
        ("1 expert x 2 tokens", 2, &[&[0, 1]]),
        ("1 expert x 3 tokens", 3, &[&[0, 1, 2]]),
    ]
}

#[test]
#[ignore = "benchmark; no model"]
fn cpu_service_bench() {
    let workers = env_usize("BENCH_WORKERS", 15) as i32;
    let n_experts = env_usize("BENCH_EXPERTS", 256);
    let calls = env_usize("BENCH_CALLS", 2000);
    let mut rng = Rng(0x5eed_cafe_f00d_1234);
    let experts = make_experts(&mut rng, n_experts);
    let Some(pool) = open_pool(workers) else { return };
    let tokens_max = 4usize;
    let tokens: Vec<f32> = (0..tokens_max * H).map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let out = vec![0.0f32; tokens_max * TOP_K * H];
    let mut bench = Bench { pool, experts, tokens, out, calls };
    for pass in 0..2 {
        for shape in shapes() {
            bench.run_shape(pass, shape);
        }
        for branch_free in [false, true] {
            bench.first_use(pass, branch_free);
        }
    }
}
