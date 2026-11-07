//! The borrowed single-dispatch group path (`DirectCpuPool::compute_group`) against the owned path the
//! serve pool used before (`PreparedJob` copies, batches of 12 through `CpuPool::start`/`join`, scatter):
//! every output bit must be identical, on every gate/up x down format pair, for groups of 1..=8 rows whose
//! experts are shared between rows. Synthetic encoded blobs: random codes, random finite FP16 block scales.
//!
//!   cargo test --release -p leleka-native-cpu-expert --test borrowed_group_parity
//!   (the ignored `group_path_cost` prints the model-free cost of both paths)
use leleka_native_cpu_expert::{
    BorrowedExpert, BorrowedGroup, CpuPool, DirectCpuPool, DownFormat, GateUpFormat, PreparedJob,
};
use std::time::Instant;

const H: usize = 2560;
const FF: usize = 640;
const TOP_K: usize = 10;
const OLD_BATCH: usize = 12;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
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

/// Random codes; every block starts with a finite FP16 scale in [2^-10, 2^-5).
fn matrix(rng: &mut Rng, bytes: usize, block: usize) -> Vec<u8> {
    let mut out: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
    for at in (0..bytes).step_by(block) {
        let exponent = 5 + rng.below(5) as u16;
        let half = (rng.below(2) as u16) << 15 | exponent << 10 | (rng.next() as u16 & 0x3ff);
        out[at..at + 2].copy_from_slice(&half.to_le_bytes());
    }
    out
}

struct Expert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}
fn bank(rng: &mut Rng, gu: GateUpFormat, down: DownFormat, count: usize) -> Vec<Expert> {
    let (gq, gb) = gate_up_block(gu);
    let (dq, db) = down_block(down);
    (0..count)
        .map(|_| Expert {
            gate: matrix(rng, H / gq * gb * FF, gb),
            up: matrix(rng, H / gq * gb * FF, gb),
            down: matrix(rng, FF / dq * db * H, db),
        })
        .collect()
}

/// A router output: `rows` rows of 10 distinct experts out of `experts`, plus the CPU mask.
fn route(rng: &mut Rng, rows: usize, experts: usize, cpu_share: usize) -> (Vec<usize>, Vec<bool>) {
    let mut ids = Vec::new();
    for _ in 0..rows {
        let mut row: Vec<usize> = Vec::new();
        while row.len() < TOP_K {
            let e = rng.below(experts);
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    let include = (0..ids.len()).map(|_| rng.below(100) < cpu_share).collect();
    (ids, include)
}

/// Experts in first-use order with their ascending `(row, slot)` pairs (original_serve_pool::plan_experts_where).
fn plan(ids: &[usize], include: &[bool]) -> Vec<(usize, Vec<(usize, usize)>)> {
    let mut jobs: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for (i, &e) in ids.iter().enumerate() {
        if !include[i] {
            continue;
        }
        let pair = (i / TOP_K, i % TOP_K);
        match jobs.iter_mut().find(|(x, _)| *x == e) {
            Some((_, pairs)) => pairs.push(pair),
            None => jobs.push((e, vec![pair])),
        }
    }
    jobs
}

/// The previous serve path: copy every role into owned boxes, build owned inputs, run batches of 12 with
/// a join between them, scatter every expert's rows into the output.
fn owned_path(
    pool: &mut CpuPool,
    gu: GateUpFormat,
    down: DownFormat,
    bank: &[Expert],
    tokens: &[f32],
    jobs: &[(usize, Vec<(usize, usize)>)],
    out: &mut [f32],
) {
    for batch in jobs.chunks(OLD_BATCH) {
        let mut prepared = Vec::with_capacity(batch.len());
        for (e, pairs) in batch {
            let x = &bank[*e];
            let mut input = Vec::with_capacity(pairs.len() * H);
            for &(row, _) in pairs {
                input.extend_from_slice(&tokens[row * H..(row + 1) * H]);
            }
            prepared.push(
                PreparedJob::new(
                    gu,
                    down,
                    x.gate.clone().into_boxed_slice(),
                    x.up.clone().into_boxed_slice(),
                    x.down.clone().into_boxed_slice(),
                    input.into_boxed_slice(),
                    pairs.len(),
                )
                .expect("owned job"),
            );
        }
        let done = pool.start(prepared, 48 << 20).expect("start").join().expect("join");
        for (job, (_, pairs)) in done.into_iter().zip(batch) {
            let values = job.into_values();
            for (i, &(row, slot)) in pairs.iter().enumerate() {
                let at = (row * TOP_K + slot) * H;
                out[at..at + H].copy_from_slice(&values[i * H..(i + 1) * H]);
            }
        }
    }
}

fn borrowed_path(
    pool: &mut DirectCpuPool,
    gu: GateUpFormat,
    down: DownFormat,
    bank: &[Expert],
    tokens: &[f32],
    jobs: &[(usize, Vec<(usize, usize)>)],
    out: &mut [f32],
) {
    let experts: Vec<BorrowedExpert<'_>> = jobs
        .iter()
        .map(|(e, pairs)| BorrowedExpert { gate: &bank[*e].gate, up: &bank[*e].up, down: &bank[*e].down, pairs })
        .collect();
    pool.compute_group(gu, down, &BorrowedGroup { tokens, experts: &experts, stride: TOP_K }, out)
        .expect("borrowed group");
}

const PAIRS: [(GateUpFormat, DownFormat); 10] = [
    (GateUpFormat::Iq3Xxs, DownFormat::Iq4Nl),
    (GateUpFormat::Iq3S, DownFormat::Iq4Nl),
    (GateUpFormat::Iq2S, DownFormat::Iq4Nl),
    (GateUpFormat::Iq4Xs, DownFormat::Iq4Nl),
    (GateUpFormat::Q2_0, DownFormat::Iq4Nl),
    (GateUpFormat::Iq3Xxs, DownFormat::Q2_0),
    (GateUpFormat::Iq3S, DownFormat::Q2_0),
    (GateUpFormat::Iq2S, DownFormat::Q2_0),
    (GateUpFormat::Iq4Xs, DownFormat::Q2_0),
    (GateUpFormat::Q2_0, DownFormat::Q2_0),
];

#[test]
fn borrowed_group_is_bit_identical_to_the_owned_batches() {
    let workers = std::env::var("PARITY_WORKERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut owned = CpuPool::new(workers).expect("owned pool");
    let mut direct = DirectCpuPool::new(workers).expect("direct pool");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut groups = 0;
    for (gu, down) in PAIRS {
        // a small bank so rows share experts and batches of 12 are crossed
        let bank = bank(&mut rng, gu, down, 40);
        for rows in [1usize, 2, 3, 4, 6, 8] {
            for share in [100usize, 50] {
                let (ids, include) = route(&mut rng, rows, bank.len(), share);
                let jobs = plan(&ids, &include);
                if jobs.is_empty() {
                    continue;
                }
                let tokens: Vec<f32> = (0..rows * H).map(|_| rng.unit()).collect();
                // different sentinels: rows the plan leaves out must stay untouched by both paths
                let mut a = vec![f32::from_bits(0x7fc0_0001); rows * TOP_K * H];
                let mut b = vec![f32::from_bits(0x7fc0_0001); rows * TOP_K * H];
                owned_path(&mut owned, gu, down, &bank, &tokens, &jobs, &mut a);
                if share != 100 {
                    // the file-mapped source's prefetch phase reads only: the group computes the same bits
                    let refs: Vec<BorrowedExpert<'_>> = jobs
                        .iter()
                        .map(|(e, pairs)| BorrowedExpert {
                            gate: &bank[*e].gate,
                            up: &bank[*e].up,
                            down: &bank[*e].down,
                            pairs,
                        })
                        .collect();
                    direct.prefetch(gu, down, &refs).expect("prefetch");
                }
                borrowed_path(&mut direct, gu, down, &bank, &tokens, &jobs, &mut b);
                let differing = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                assert_eq!(differing, 0, "{gu:?} x {down:?} rows={rows} share={share}: {differing} floats differ");
                // A digest of every output bit: compared across builds to prove a kernel change bit-exact.
                let digest = b
                    .iter()
                    .fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3));
                eprintln!("DIGEST {gu:?} {down:?} rows={rows} share={share} {digest:016x}");
                let computed: usize = jobs.iter().map(|(_, p)| p.len()).sum();
                assert!(
                    b.iter().filter(|v| v.is_finite()).count() == computed * H,
                    "{gu:?} x {down:?}: only planned rows written, all finite"
                );
                groups += 1;
            }
        }
    }
    eprintln!("bit-identical groups: {groups}");
}

#[test]
fn borrowed_group_refuses_bad_shapes_without_touching_out() {
    let mut direct = DirectCpuPool::new(2).expect("direct pool");
    let mut rng = Rng(7);
    let (gu, down) = (GateUpFormat::Iq3S, DownFormat::Iq4Nl);
    let bank = bank(&mut rng, gu, down, 2);
    let tokens = vec![0.25f32; 2 * H];
    let mut out = vec![-3.0f32; 2 * TOP_K * H];
    let pairs_a = [(0usize, 1usize)];
    let duplicate = [(0usize, 1usize)];
    let out_of_rows = [(2usize, 0usize)];
    let wide_slot = [(0usize, TOP_K)];
    let x = |pairs| BorrowedExpert { gate: &bank[0].gate, up: &bank[0].up, down: &bank[0].down, pairs };
    let y = |pairs| BorrowedExpert { gate: &bank[1].gate, up: &bank[1].up, down: &bank[1].down, pairs };
    for experts in [vec![x(&pairs_a), y(&duplicate)], vec![x(&out_of_rows)], vec![x(&wide_slot)], vec![]] {
        let group = BorrowedGroup { tokens: &tokens, experts: &experts, stride: TOP_K };
        assert!(direct.compute_group(gu, down, &group, &mut out).is_err());
    }
    let short = BorrowedExpert { gate: &bank[0].gate[1..], up: &bank[0].up, down: &bank[0].down, pairs: &pairs_a };
    assert!(
        direct
            .compute_group(gu, down, &BorrowedGroup { tokens: &tokens, experts: &[short], stride: TOP_K }, &mut out)
            .is_err()
    );
    let wrong_format = [x(&pairs_a)];
    assert!(
        direct
            .compute_group(
                GateUpFormat::Iq3Xxs,
                down,
                &BorrowedGroup { tokens: &tokens, experts: &wrong_format, stride: TOP_K },
                &mut out
            )
            .is_err()
    );
    let mut nan = tokens.clone();
    nan[5] = f32::NAN;
    assert!(
        direct
            .compute_group(gu, down, &BorrowedGroup { tokens: &nan, experts: &wrong_format, stride: TOP_K }, &mut out)
            .is_err()
    );
    assert!(out.iter().all(|&v| v == -3.0), "a refused group writes nothing");
    // and the pool still serves a good group afterwards
    let good = [x(&pairs_a)];
    direct
        .compute_group(gu, down, &BorrowedGroup { tokens: &tokens, experts: &good, stride: TOP_K }, &mut out)
        .expect("good group");
    assert!(out[H..2 * H].iter().all(|v| v.is_finite()));
}

/// The previous runtime prepare step per expert also copied each role out of the source (`block`) and
/// scanned every block header (`encoded_finite`) before `PreparedJob::new` copied them again.
fn owned_path_with_source_copy(
    pool: &mut CpuPool,
    gu: GateUpFormat,
    down: DownFormat,
    bank: &[Expert],
    tokens: &[f32],
    jobs: &[(usize, Vec<(usize, usize)>)],
    out: &mut [f32],
) {
    let (_, gb) = gate_up_block(gu);
    let (_, db) = down_block(down);
    let scan = |bytes: &[u8], block: usize| {
        bytes.chunks_exact(block).all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
    };
    for batch in jobs.chunks(OLD_BATCH) {
        let mut prepared = Vec::with_capacity(batch.len());
        for (e, pairs) in batch {
            let x = &bank[*e];
            let (g, u, d) =
                (x.gate.clone().into_boxed_slice(), x.up.clone().into_boxed_slice(), x.down.clone().into_boxed_slice());
            assert!(scan(&g, gb) && scan(&u, gb) && scan(&d, db));
            let mut input = Vec::with_capacity(pairs.len() * H);
            for &(row, _) in pairs {
                input.extend_from_slice(&tokens[row * H..(row + 1) * H]);
            }
            prepared
                .push(PreparedJob::new(gu, down, g, u, d, input.into_boxed_slice(), pairs.len()).expect("owned job"));
        }
        let done = pool.start(prepared, 48 << 20).expect("start").join().expect("join");
        for (job, (_, pairs)) in done.into_iter().zip(batch) {
            let values = job.into_values();
            for (i, &(row, slot)) in pairs.iter().enumerate() {
                let at = (row * TOP_K + slot) * H;
                out[at..at + H].copy_from_slice(&values[i * H..(i + 1) * H]);
            }
        }
    }
}

/// Model-free cost of one decode round's CPU share: 48 groups of `GROUP_ROWS` rows, `GROUP_SHARE`% of the
/// entries on the CPU, experts drawn from a bank larger than the LLC. Same workers for both paths.
#[test]
#[ignore = "benchmark; prints the cost of both group paths"]
fn group_path_cost() {
    let env = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let workers = env("BENCH_WORKERS", 15) as i32;
    let rows = env("GROUP_ROWS", 4);
    let share = env("GROUP_SHARE", 50);
    let rounds = env("ROUNDS", 5);
    let (gu, down) = (GateUpFormat::Iq3S, DownFormat::Iq4Nl);
    let mut rng = Rng(42);
    let bank = bank(&mut rng, gu, down, env("BANK_EXPERTS", 256));
    let mut owned = CpuPool::new(workers).expect("owned pool");
    let mut direct = DirectCpuPool::new(workers).expect("direct pool");
    let groups: Vec<(Vec<f32>, Vec<(usize, Vec<(usize, usize)>)>)> = (0..48 * rounds)
        .map(|_| {
            let (ids, include) = route(&mut rng, rows, bank.len(), share);
            ((0..rows * H).map(|_| rng.unit()).collect(), plan(&ids, &include))
        })
        .collect();
    let experts: usize = groups.iter().map(|(_, j)| j.len()).sum();
    let mut out = vec![0.0f32; rows * TOP_K * H];
    for arm in ["owned+source-copy", "owned", "borrowed", "owned+source-copy", "owned", "borrowed"] {
        let started = Instant::now();
        for (tokens, jobs) in &groups {
            match arm {
                "borrowed" => borrowed_path(&mut direct, gu, down, &bank, tokens, jobs, &mut out),
                "owned" => owned_path(&mut owned, gu, down, &bank, tokens, jobs, &mut out),
                _ => owned_path_with_source_copy(&mut owned, gu, down, &bank, tokens, jobs, &mut out),
            }
        }
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let gb = experts as f64 * (bank[0].gate.len() * 2 + bank[0].down.len()) as f64 / 1e9;
        eprintln!(
            "BENCH {arm:>18}: workers={workers} rows={rows} share={share}% {:.2} experts/group, {:.2} ms/round (48 \
            groups), {:.1} GB/s of expert bytes",
            experts as f64 / groups.len() as f64,
            ms / rounds as f64,
            gb / (ms / 1e3)
        );
    }
}
