//! Thread lifecycle and epoch-protocol stress of the CPU expert pool (model-free, synthetic encoded blobs).
//!
//!   cargo test --release -p leleka-native-cpu-expert --test pool_lifecycle
//!
//! Both tests need a Linux x86_64 host with AVX2 and an 8 MiB-or-smaller stack limit (the pool refuses otherwise)
//! and skip with a message when the pool is unavailable.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use leleka_native_cpu_expert::{BorrowedExpert, BorrowedGroup, DirectCpuPool, DownFormat, GateUpFormat};
use std::{
    fs,
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

const H: usize = 2560;
const FF: usize = 640;
const STRIDE: usize = 10;
const GU: GateUpFormat = GateUpFormat::Iq3S; // 256-value blocks of 110 bytes
const DOWN: DownFormat = DownFormat::Iq4Nl; // 32-value blocks of 18 bytes

/// The tests count OS threads by name, so they must not overlap.
static SERIAL: Mutex<()> = Mutex::new(());

/// Pool worker threads alive in this process (`strata-expert-N`, comm is truncated to 15 bytes).
fn expert_threads() -> usize {
    fs::read_dir("/proc/self/task")
        .expect("/proc/self/task")
        .filter_map(|entry| fs::read_to_string(entry.ok()?.path().join("comm")).ok())
        .filter(|name| name.starts_with("strata-expert-"))
        .count()
}

fn settles_to(expected: usize) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if expert_threads() == expected {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    expert_threads() == expected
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
/// Random codes; every block starts with a finite FP16 scale in [2^-10, 2^-5).
fn matrix(rng: &mut Rng, bytes: usize, block: usize) -> Vec<u8> {
    let mut out: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
    for at in (0..bytes).step_by(block) {
        let half = ((rng.next() % 2) as u16) << 15 | (5 + (rng.next() % 5) as u16) << 10 | (rng.next() as u16 & 0x3ff);
        out[at..at + 2].copy_from_slice(&half.to_le_bytes());
    }
    out
}
struct Expert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}
fn bank(count: usize) -> Vec<Expert> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    (0..count)
        .map(|_| Expert {
            gate: matrix(&mut rng, H / 256 * 110 * FF, 110),
            up: matrix(&mut rng, H / 256 * 110 * FF, 110),
            down: matrix(&mut rng, FF / 32 * 18 * H, 18),
        })
        .collect()
}
fn tokens(rows: usize) -> Vec<f32> {
    let mut rng = Rng(42);
    (0..rows * H).map(|_| ((rng.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
}
fn pool(workers: i32) -> Option<DirectCpuPool> {
    match DirectCpuPool::new(workers) {
        Ok(pool) => Some(pool),
        Err(error) => {
            eprintln!("SKIP: CPU expert pool unavailable here: {error:?}");
            None
        }
    }
}
/// Every expert serves two (token, slot) pairs; all rows `token * STRIDE + slot` are distinct.
fn pairs_of(expert: usize, tokens: usize) -> Vec<(usize, usize)> {
    vec![(expert % tokens, expert), ((expert + 1) % tokens, expert)]
}
fn run(
    pool: &mut DirectCpuPool,
    bank: &[Expert],
    tokens: &[f32],
    out: &mut [f32],
) -> Result<(), leleka_native_cpu_expert::Error> {
    let rows = tokens.len() / H;
    let pairs: Vec<Vec<(usize, usize)>> = (0..bank.len()).map(|e| pairs_of(e, rows)).collect();
    let experts: Vec<BorrowedExpert<'_>> = bank
        .iter()
        .zip(&pairs)
        .map(|(e, pairs)| BorrowedExpert { gate: &e.gate, up: &e.up, down: &e.down, pairs })
        .collect();
    pool.compute_group(GU, DOWN, &BorrowedGroup { tokens, experts: &experts, stride: STRIDE }, out)
}

/// Dropping the pool must stop AND join every worker: no thread may outlive it (a worker that survived `Drop` could
/// still hold raw pointers into caller memory), including after a refused (non-finite) group.
#[test]
fn dropping_the_pool_joins_every_worker() {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    assert_eq!(expert_threads(), 0, "no pool worker before the test");
    let bank = bank(4);
    let good = tokens(4);
    let mut bad = good.clone();
    bad[7] = f32::NAN;
    for round in 0..6 {
        let Some(mut pool) = pool(3) else { return };
        let mut out = vec![0.0f32; 4 * STRIDE * H];
        run(&mut pool, &bank, &good, &mut out).expect("good group");
        assert_eq!(expert_threads(), pool.workers(), "round {round}: every worker is alive and parked");
        assert!(run(&mut pool, &bank, &bad, &mut out).is_err(), "round {round}: non-finite input is refused");
        drop(pool);
        assert!(settles_to(0), "round {round}: a pool worker survived Drop");
    }
}

/// Back-to-back groups separated by idle gaps shorter and longer than the 20 ms spin window (workers spinning, then
/// asleep on the condvar, then woken while a new epoch is published) must stay bit-identical to the first
/// result. A delayed sleeper carrying an old epoch into the claim, or a host that mutated the batch before every
/// worker parked, would show up as a changed or missing output row.
#[test]
fn repeated_groups_across_idle_gaps_are_bit_identical() {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut pool) = pool(4) else { return };
    let bank = bank(6);
    let tokens = tokens(4);
    let mut reference = vec![-3.0f32; 4 * STRIDE * H];
    run(&mut pool, &bank, &tokens, &mut reference).expect("reference group");
    let written: usize = (0..bank.len()).map(|e| pairs_of(e, 4).len()).sum();
    assert_eq!(
        reference.as_chunks::<H>().0.iter().filter(|row| row.iter().all(|v| v.is_finite() && *v != -3.0)).count(),
        written
    );
    let gaps = [0u64, 0, 0, 200, 0, 3_000, 0, 0, 25_000];
    for round in 0..180 {
        thread::sleep(Duration::from_micros(gaps[round % gaps.len()]));
        let mut out = vec![-3.0f32; 4 * STRIDE * H];
        run(&mut pool, &bank, &tokens, &mut out).expect("repeat group");
        let same = out.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "round {round}: output differs from the reference (gap {} us)", gaps[round % gaps.len()]);
    }
}

fn threads_named(prefix: &str) -> usize {
    fs::read_dir("/proc/self/task")
        .expect("/proc/self/task")
        .filter_map(|entry| fs::read_to_string(entry.ok()?.path().join("comm")).ok())
        .filter(|name| name.starts_with(prefix))
        .count()
}
fn settles_named(prefix: &str, expected: usize) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if threads_named(prefix) == expected {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    threads_named(prefix) == expected
}

/// The owned-batch pool of two workers, or None (with a note) where it is unavailable.
fn owned_pool() -> Option<leleka_native_cpu_expert::CpuPool> {
    match leleka_native_cpu_expert::CpuPool::new(2) {
        Ok(pool) => Some(pool),
        Err(error) => {
            eprintln!("SKIP: CPU expert pool unavailable here: {error:?}");
            None
        }
    }
}

/// The first expert of `bank` as one owned job over a single token row.
fn prepared_job(bank: &[Expert]) -> leleka_native_cpu_expert::PreparedJob {
    leleka_native_cpu_expert::PreparedJob::new(
        leleka_native_cpu_expert::ExpertFormats { gu: GU, down: DOWN },
        leleka_native_cpu_expert::ExpertBytes {
            gate: bank[0].gate.clone().into_boxed_slice(),
            up: bank[0].up.clone().into_boxed_slice(),
            down: bank[0].down.clone().into_boxed_slice(),
        },
        tokens(1).into_boxed_slice(),
        1,
    )
    .expect("prepared job")
}

/// The owned-batch coordinator (`CpuPool`: a coordinator thread that owns the native pool, jobs moved by value) must
/// join the coordinator and all its workers on drop, after a completed batch.
#[test]
fn owned_pool_drop_joins_coordinator_and_workers() {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    assert_eq!(threads_named("leleka-cpu-miss"), 0);
    let Some(mut owned) = owned_pool() else { return };
    let bank = bank(1);
    let done = owned.start(vec![prepared_job(&bank)], 64 << 20).expect("start").join().expect("join");
    assert_eq!(done.len(), 1);
    assert!(done.into_iter().next().expect("one job").into_values().iter().all(|v| v.is_finite()));
    assert_eq!(threads_named("leleka-cpu-miss"), 1);
    assert_eq!(expert_threads(), owned.workers());
    drop(owned);
    assert!(settles_named("leleka-cpu-miss", 0), "the coordinator thread survived Drop");
    assert!(settles_to(0), "a pool worker survived the coordinator's Drop");
}

/// The Original-style `ExpertPool` (public, not used by the serve path) has the same obligation: Drop stops and joins.
#[test]
fn general_pool_drop_joins_every_worker() {
    use leleka_native_cpu_expert::{rust_general_pool::ExpertPool, rust_topology::PoolAffinity};
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    // comm is truncated to 15 bytes: "strata-general-"
    assert_eq!(threads_named("strata-general-"), 0);
    for round in 0..4 {
        let pool = match ExpertPool::new(3, false, true, PoolAffinity::All) {
            Ok(pool) => pool,
            Err(error) => {
                eprintln!("SKIP: general expert pool unavailable here: {error:?}");
                return;
            }
        };
        assert!(settles_named("strata-general-", pool.workers()), "round {round}: workers alive");
        drop(pool);
        assert!(settles_named("strata-general-", 0), "round {round}: a general-pool worker survived Drop");
    }
}
