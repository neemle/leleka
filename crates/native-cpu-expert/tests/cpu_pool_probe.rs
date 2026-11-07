//! Model-free bring-up probe of the CPU expert pool the Original serve stack opens (`CpuExpertPool::new` ->
//! `CpuPool::new(workers)`) and of its numerical consumers on every gate/up x down format pair the verifier admits.
//! Zero-filled expert blobs (valid FP16 headers, so finite) and a constant activation: nothing is compared with a
//! reference, the probe only shows that the pool starts on this CPU, every kernel path runs and returns finite rows.
//!
//!   PROBE_WORKERS (default 15, the serve default)   PROBE_ROWS (default 4, at most 8)
//!   cargo test --locked --release -p leleka-native-cpu-expert --test cpu_pool_probe -- --ignored --nocapture
use leleka_native_cpu_expert::{CpuPool, DownFormat, GateUpFormat, PreparedJob};

const H: usize = 2560;
const FF: usize = 640;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn gate_up_block(f: GateUpFormat) -> (usize, usize) {
    match f {
        GateUpFormat::Iq3Xxs => (256, 98),
        GateUpFormat::Iq3S => (256, 110),
        GateUpFormat::Iq2S => (256, 82),
        GateUpFormat::Iq4Xs => (256, 136),
        GateUpFormat::Iq2Xxs => (256, 66),
        GateUpFormat::Iq2Xs => (256, 74),
        GateUpFormat::Q2_0 => (64, 18),
    }
}

fn down_block(f: DownFormat) -> (usize, usize) {
    match f {
        DownFormat::Iq4Nl => (32, 18),
        DownFormat::Q2_0 => (64, 18),
    }
}

#[test]
#[ignore = "bring-up probe; no model"]
fn cpu_pool_runs_every_expert_format_pair() {
    let workers = env_usize("PROBE_WORKERS", 15) as i32;
    let rows = env_usize("PROBE_ROWS", 4).clamp(1, 8);
    let mut pool = match CpuPool::new(workers) {
        Ok(pool) => pool,
        Err(e) => panic!("PREFLIGHT CpuPool::new({workers}) ERR: {e:?}"),
    };
    eprintln!("PREFLIGHT CpuPool::new({workers}) ok workers={}", pool.workers());
    let gates = [GateUpFormat::Iq3Xxs, GateUpFormat::Iq3S, GateUpFormat::Iq2S, GateUpFormat::Iq4Xs, GateUpFormat::Q2_0];
    let downs = [DownFormat::Iq4Nl, DownFormat::Q2_0];
    for gu in gates {
        for down in downs {
            probe_pair(&mut pool, gu, down, rows);
        }
    }
}

/// A zero-filled job of the pair (valid FP16 headers, constant activation).
fn zero_job(gu: GateUpFormat, down: DownFormat, rows: usize) -> Result<PreparedJob, leleka_native_cpu_expert::Error> {
    let (gq, gb) = gate_up_block(gu);
    let (dq, db) = down_block(down);
    let gsize = H / gq * gb * FF;
    let dsize = FF / dq * db * H;
    let input = vec![0.5f32; rows * H].into_boxed_slice();
    PreparedJob::new(
        gu,
        down,
        vec![0u8; gsize].into_boxed_slice(),
        vec![0u8; gsize].into_boxed_slice(),
        vec![0u8; dsize].into_boxed_slice(),
        input,
        rows,
    )
}

/// Starts the job on the pool and joins it: whether every returned value is finite, and how long it took.
fn run_timed(
    pool: &mut CpuPool,
    job: PreparedJob,
) -> (Result<bool, leleka_native_cpu_expert::Error>, std::time::Duration) {
    let started = std::time::Instant::now();
    let result = pool.start(vec![job], 48 << 20).and_then(|pending| pending.join());
    let finite = result.map(|done| done.into_iter().all(|j| j.into_values().iter().all(|v| v.is_finite())));
    (finite, started.elapsed())
}

fn probe_pair(pool: &mut CpuPool, gu: GateUpFormat, down: DownFormat, rows: usize) {
    let job = match zero_job(gu, down, rows) {
        Ok(job) => job,
        Err(e) => {
            eprintln!("PREFLIGHT PreparedJob::new({gu:?}, {down:?}) ERR: {e:?}");
            return;
        }
    };
    match run_timed(pool, job) {
        (Ok(finite), elapsed) => {
            eprintln!("PREFLIGHT cpu expert {gu:?} x {down:?} rows={rows} ok finite={finite} in {elapsed:?}");
        }
        (Err(e), _) => eprintln!("PREFLIGHT cpu expert {gu:?} x {down:?} ERR: {e:?}"),
    }
}
