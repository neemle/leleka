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

#[path = "borrowed_group_parity/cost_bench.rs"]
mod cost_bench;
use cost_bench::{CostShape, cost_groups, env_usize, report_arm, time_arm};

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

/// The token rows an expert serves, concatenated in pair order.
fn gather_input(tokens: &[f32], pairs: &[(usize, usize)]) -> Box<[f32]> {
    let mut input = Vec::with_capacity(pairs.len() * H);
    for &(row, _) in pairs {
        input.extend_from_slice(&tokens[row * H..(row + 1) * H]);
    }
    input.into_boxed_slice()
}

/// One owned job of the previous serve path: every role copied into its own box.
fn owned_job(gu: GateUpFormat, down: DownFormat, x: &Expert, tokens: &[f32], pairs: &[(usize, usize)]) -> PreparedJob {
    let input = gather_input(tokens, pairs);
    PreparedJob::new(
        gu,
        down,
        x.gate.clone().into_boxed_slice(),
        x.up.clone().into_boxed_slice(),
        x.down.clone().into_boxed_slice(),
        input,
        pairs.len(),
    )
    .expect("owned job")
}

/// Runs one batch of owned jobs and scatters every expert's rows into the output.
fn run_and_scatter(
    pool: &mut CpuPool,
    prepared: Vec<PreparedJob>,
    batch: &[(usize, Vec<(usize, usize)>)],
    out: &mut [f32],
) {
    let done = pool.start(prepared, 48 << 20).expect("start").join().expect("join");
    for (job, (_, pairs)) in done.into_iter().zip(batch) {
        let values = job.into_values();
        for (i, &(row, slot)) in pairs.iter().enumerate() {
            let at = (row * TOP_K + slot) * H;
            out[at..at + H].copy_from_slice(&values[i * H..(i + 1) * H]);
        }
    }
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
        let prepared: Vec<PreparedJob> =
            batch.iter().map(|(e, pairs)| owned_job(gu, down, &bank[*e], tokens, pairs)).collect();
        run_and_scatter(pool, prepared, batch, out);
    }
}

fn borrowed_experts<'a>(bank: &'a [Expert], jobs: &'a [(usize, Vec<(usize, usize)>)]) -> Vec<BorrowedExpert<'a>> {
    jobs.iter()
        .map(|(e, pairs)| BorrowedExpert { gate: &bank[*e].gate, up: &bank[*e].up, down: &bank[*e].down, pairs })
        .collect()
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
    let experts = borrowed_experts(bank, jobs);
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

/// Both pools and the random source of one parity run.
struct Rig {
    owned: CpuPool,
    direct: DirectCpuPool,
    rng: Rng,
}

/// A digest of every output bit: compared across builds to prove a kernel change bit-exact.
fn digest_of(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3))
}

/// One group of `rows` rows with `share` percent of the entries on the CPU through both paths; false when the plan is
/// empty.
fn check_group(
    rig: &mut Rig,
    (gu, down): (GateUpFormat, DownFormat),
    bank: &[Expert],
    rows: usize,
    share: usize,
) -> bool {
    let (ids, include) = route(&mut rig.rng, rows, bank.len(), share);
    let jobs = plan(&ids, &include);
    if jobs.is_empty() {
        return false;
    }
    let tokens: Vec<f32> = (0..rows * H).map(|_| rig.rng.unit()).collect();
    // different sentinels: rows the plan leaves out must stay untouched by both paths
    let (mut a, mut b) = (sentinel_rows(rows), sentinel_rows(rows));
    owned_path(&mut rig.owned, gu, down, bank, &tokens, &jobs, &mut a);
    if share != 100 {
        // the file-mapped source's prefetch phase reads only: the group computes the same bits
        rig.direct.prefetch(gu, down, &borrowed_experts(bank, &jobs)).expect("prefetch");
    }
    borrowed_path(&mut rig.direct, gu, down, bank, &tokens, &jobs, &mut b);
    let differing = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(differing, 0, "{gu:?} x {down:?} rows={rows} share={share}: {differing} floats differ");
    eprintln!("DIGEST {gu:?} {down:?} rows={rows} share={share} {:016x}", digest_of(&b));
    let computed: usize = jobs.iter().map(|(_, p)| p.len()).sum();
    assert_only_planned_rows(&b, computed, (gu, down));
    true
}

/// An output buffer filled with a NaN sentinel: a row nobody writes stays visibly untouched.
fn sentinel_rows(rows: usize) -> Vec<f32> {
    vec![f32::from_bits(0x7fc0_0001); rows * TOP_K * H]
}

fn assert_only_planned_rows(out: &[f32], computed: usize, (gu, down): (GateUpFormat, DownFormat)) {
    assert!(
        out.iter().filter(|v| v.is_finite()).count() == computed * H,
        "{gu:?} x {down:?}: only planned rows written, all finite"
    );
}

#[test]
fn borrowed_group_is_bit_identical_to_the_owned_batches() {
    let workers = std::env::var("PARITY_WORKERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let owned = CpuPool::new(workers).expect("owned pool");
    let direct = DirectCpuPool::new(workers).expect("direct pool");
    let mut rig = Rig { owned, direct, rng: Rng(0x9e37_79b9_7f4a_7c15) };
    let mut groups = 0;
    for (gu, down) in PAIRS {
        // a small bank so rows share experts and batches of 12 are crossed
        let bank = bank(&mut rig.rng, gu, down, 40);
        for rows in [1usize, 2, 3, 4, 6, 8] {
            for share in [100usize, 50] {
                groups += usize::from(check_group(&mut rig, (gu, down), &bank, rows, share));
            }
        }
    }
    eprintln!("bit-identical groups: {groups}");
}

/// Compute the group of `experts` with the pool's call; the group is the one-expert-per-entry shape of these tests.
fn compute(
    direct: &mut DirectCpuPool,
    (gu, down): (GateUpFormat, DownFormat),
    tokens: &[f32],
    experts: &[BorrowedExpert<'_>],
    out: &mut [f32],
) -> Result<(), leleka_native_cpu_expert::Error> {
    direct.compute_group(gu, down, &BorrowedGroup { tokens, experts, stride: TOP_K }, out)
}

/// One expert of the bank over the given pairs.
fn expert_over<'a>(bank: &'a [Expert], at: usize, pairs: &'a [(usize, usize)]) -> BorrowedExpert<'a> {
    BorrowedExpert { gate: &bank[at].gate, up: &bank[at].up, down: &bank[at].down, pairs }
}

#[test]
fn borrowed_group_refuses_bad_shapes_without_touching_out() {
    let mut direct = DirectCpuPool::new(2).expect("direct pool");
    let mut rng = Rng(7);
    let formats = (GateUpFormat::Iq3S, DownFormat::Iq4Nl);
    let bank = bank(&mut rng, formats.0, formats.1, 2);
    let tokens = vec![0.25f32; 2 * H];
    let mut out = vec![-3.0f32; 2 * TOP_K * H];
    let pairs_a = [(0usize, 1usize)];
    assert_bad_pairs_refused(&mut direct, formats, &bank, &tokens, &mut out);
    assert_bad_inputs_refused(&mut direct, formats, &bank, &tokens, &mut out);
    assert!(out.iter().all(|&v| v == -3.0), "a refused group writes nothing");
    // and the pool still serves a good group afterwards
    let good = [expert_over(&bank, 0, &pairs_a)];
    compute(&mut direct, formats, &tokens, &good, &mut out).expect("good group");
    assert!(out[H..2 * H].iter().all(|v| v.is_finite()));
}

/// Duplicate (row, slot) pairs, a row beyond the tokens, a slot beyond the stride and no expert at all are refused.
fn assert_bad_pairs_refused(
    direct: &mut DirectCpuPool,
    formats: (GateUpFormat, DownFormat),
    bank: &[Expert],
    tokens: &[f32],
    out: &mut [f32],
) {
    let pairs_a = [(0usize, 1usize)];
    let duplicate = [(0usize, 1usize)];
    let out_of_rows = [(2usize, 0usize)];
    let wide_slot = [(0usize, TOP_K)];
    let x = |pairs| expert_over(bank, 0, pairs);
    let y = |pairs| expert_over(bank, 1, pairs);
    for experts in [vec![x(&pairs_a), y(&duplicate)], vec![x(&out_of_rows)], vec![x(&wide_slot)], vec![]] {
        assert!(compute(direct, formats, tokens, &experts, out).is_err());
    }
}

/// A short blob, a format that does not match the blob and a non-finite activation are refused.
fn assert_bad_inputs_refused(
    direct: &mut DirectCpuPool,
    (gu, down): (GateUpFormat, DownFormat),
    bank: &[Expert],
    tokens: &[f32],
    out: &mut [f32],
) {
    let pairs_a = [(0usize, 1usize)];
    let short = BorrowedExpert { gate: &bank[0].gate[1..], up: &bank[0].up, down: &bank[0].down, pairs: &pairs_a };
    assert!(compute(direct, (gu, down), tokens, &[short], out).is_err());
    let wrong_format = [expert_over(bank, 0, &pairs_a)];
    assert!(compute(direct, (GateUpFormat::Iq3Xxs, down), tokens, &wrong_format, out).is_err());
    let mut nan = tokens.to_vec();
    nan[5] = f32::NAN;
    assert!(compute(direct, (gu, down), &nan, &wrong_format, out).is_err());
}

/// Model-free cost of one decode round's CPU share: 48 groups of `GROUP_ROWS` rows, `GROUP_SHARE`% of the
/// entries on the CPU, experts drawn from a bank larger than the LLC. Same workers for both paths.
#[test]
#[ignore = "benchmark; prints the cost of both group paths"]
fn group_path_cost() {
    let shape = CostShape {
        workers: env_usize("BENCH_WORKERS", 15) as i32,
        rows: env_usize("GROUP_ROWS", 4),
        share: env_usize("GROUP_SHARE", 50),
        rounds: env_usize("ROUNDS", 5),
    };
    let formats = (GateUpFormat::Iq3S, DownFormat::Iq4Nl);
    let mut rng = Rng(42);
    let bank = bank(&mut rng, formats.0, formats.1, env_usize("BANK_EXPERTS", 256));
    let mut owned = CpuPool::new(shape.workers).expect("owned pool");
    let mut direct = DirectCpuPool::new(shape.workers).expect("direct pool");
    let groups = cost_groups(&mut rng, &bank, &shape);
    let experts: usize = groups.iter().map(|(_, j)| j.len()).sum();
    let mut out = vec![0.0f32; shape.rows * TOP_K * H];
    for arm in ["owned+source-copy", "owned", "borrowed", "owned+source-copy", "owned", "borrowed"] {
        let ms = time_arm(arm, (&mut owned, &mut direct), formats, &bank, &groups, &mut out);
        report_arm(arm, &shape, (experts, groups.len()), ms, &bank[0]);
    }
}
