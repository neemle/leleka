//! Model-free timing of the serve path's CPU expert dispatch (`DirectCpuPool::compute_group`, the call one
//! verify-window layer makes):
//! IQ3_S gate/up and IQ4_NL down experts of the Flash-Next shape (H 2560, FF 640) with random valid blocks, cycled over
//! EXPERTS distinct
//! experts (default 256, ~600 MB, past every L3) so every call reads its weights from DRAM as the decode does. Prints
//! microseconds per call
//! and, with LELEKA_POOL_TIMING=1, the host's stage split (see `POOL_TIMING_NAMES`).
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

#[test]
#[ignore = "benchmark; no model"]
fn cpu_service_bench() {
    let workers = env_usize("BENCH_WORKERS", 15) as i32;
    let n_experts = env_usize("BENCH_EXPERTS", 256);
    let calls = env_usize("BENCH_CALLS", 2000);
    let mut rng = Rng(0x5eed_cafe_f00d_1234);
    let experts: Vec<Expert> = (0..n_experts)
        .map(|_| Expert {
            gate: blocks(&mut rng, FF * H / 256, 110),
            up: blocks(&mut rng, FF * H / 256, 110),
            down: blocks(&mut rng, H * FF / 32, 18),
        })
        .collect();
    let mut pool = match DirectCpuPool::new(workers) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("SKIP: pool did not start ({e:?})");
            return;
        }
    };
    let tokens_max = 4usize;
    let tokens: Vec<f32> = (0..tokens_max * H).map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut out = vec![0.0f32; tokens_max * TOP_K * H];
    // (label, rows in the window, per expert: the token rows it serves)
    let shapes: [(&str, usize, &[&[usize]]); 5] = [
        ("1 expert x 1 token", 1, &[&[0]]),
        ("2 experts x 1 token", 2, &[&[0], &[1]]),
        ("3 experts x 1 token", 3, &[&[0], &[1], &[2]]),
        ("1 expert x 2 tokens", 2, &[&[0, 1]]),
        ("1 expert x 3 tokens", 3, &[&[0, 1, 2]]),
    ];
    for pass in 0..2 {
        for (label, rows, members) in shapes {
            let mut next = 0usize;
            let _ = pool.take_timing();
            let start = std::time::Instant::now();
            for _ in 0..calls {
                let pairs: Vec<Vec<(usize, usize)>> =
                    members.iter().enumerate().map(|(slot, toks)| toks.iter().map(|&t| (t, slot)).collect()).collect();
                let group_experts: Vec<BorrowedExpert<'_>> = pairs
                    .iter()
                    .map(|p| {
                        let x = &experts[next % n_experts];
                        next += 1;
                        BorrowedExpert { gate: &x.gate, up: &x.up, down: &x.down, pairs: p }
                    })
                    .collect();
                let group = BorrowedGroup { tokens: &tokens[..rows * H], experts: &group_experts, stride: TOP_K };
                pool.compute_group(GateUpFormat::Iq3S, DownFormat::Iq4Nl, &group, &mut out[..rows * TOP_K * H])
                    .expect("compute_group");
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / calls as f64;
            let n = members.len() as f64;
            let mut line = format!(
                "pass {pass} {label}: {us:.1} us per call, {:.1} us per expert, {:.1} GB/s",
                us / n,
                n * 2.33e6 / us / 1e3
            );
            if let Some(t) = pool.take_timing() {
                line.push_str(" |");
                for (name, ms) in POOL_TIMING_NAMES.iter().zip(t) {
                    line.push_str(&format!(" {}={:.1}", name.trim_start_matches("cpu.t."), ms * 1e3 / calls as f64));
                }
            }
            eprintln!("{line}");
        }
        // First use of an expert in the serve path: the single-threaded admission scan (every block's FP16 scale, as
        // `encoded_finite::validate_row`) then the compute; the scan written with an early-exit branch per block (main)
        // and branch-free.
        for branch_free in [false, true] {
            let mut next = 0usize;
            let pairs = [(0usize, 0usize)];
            let start = std::time::Instant::now();
            let mut t_scan = 0.0f64;
            for _ in 0..calls {
                let x = &experts[next % n_experts];
                next += 1;
                let t1 = std::time::Instant::now();
                let mut bad = false;
                for (m, block) in [(&x.gate, 110usize), (&x.up, 110), (&x.down, 18)] {
                    if branch_free {
                        let mut acc = 0u32;
                        for b in m.chunks_exact(block) {
                            acc |= u32::from(u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00);
                        }
                        bad |= acc != 0;
                    } else {
                        for b in m.chunks_exact(block) {
                            if u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00 {
                                bad = true;
                                break;
                            }
                        }
                    }
                }
                assert!(!std::hint::black_box(bad));
                t_scan += t1.elapsed().as_secs_f64();
                let e = [BorrowedExpert { gate: &x.gate, up: &x.up, down: &x.down, pairs: &pairs }];
                let group = BorrowedGroup { tokens: &tokens[..H], experts: &e, stride: TOP_K };
                pool.compute_group(GateUpFormat::Iq3S, DownFormat::Iq4Nl, &group, &mut out[..TOP_K * H])
                    .expect("compute_group");
            }
            let _ = pool.take_timing();
            eprintln!(
                "pass {pass} first use, branch_free={branch_free}: {:.1} us per expert (scan {:.1}, compute the rest)",
                start.elapsed().as_secs_f64() * 1e6 / calls as f64,
                t_scan * 1e6 / calls as f64
            );
        }
    }
}
