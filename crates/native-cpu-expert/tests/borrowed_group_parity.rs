//! The borrowed single-dispatch group path (`DirectCpuPool::compute_group`) against the owned path the
//! serve pool used before (`PreparedJob` copies, batches of 12 through `CpuPool::start`/`join`, scatter):
//! every output bit must be identical, on every gate/up x down format pair, for groups of 1..=8 rows whose
//! experts are shared between rows. Synthetic encoded blobs: random codes, random finite FP16 block scales.
//!
//!   cargo test --release -p leleka-native-cpu-expert --test borrowed_group_parity
//!   (the ignored `group_path_cost` prints the model-free cost of both paths)
use leleka_native_cpu_expert::{
    BorrowedExpert, BorrowedGroup, CpuPool, DirectCpuPool, DownFormat, ExpertBytes, ExpertFormats, GateUpFormat,
    PreparedJob,
};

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

/// One planned expert: its index in the bank and the `(row, slot)` pairs it serves, in ascending order.
type Job = (usize, Vec<(usize, usize)>);

/// The inputs both group paths run on.
#[derive(Clone, Copy)]
struct Work<'a> {
    gu: GateUpFormat,
    down: DownFormat,
    bank: &'a [Expert],
    tokens: &'a [f32],
    jobs: &'a [Job],
}

/// The tokens of the rows an expert serves, one after the other.
fn gather_input(tokens: &[f32], pairs: &[(usize, usize)]) -> Vec<f32> {
    let mut input = Vec::with_capacity(pairs.len() * H);
    for &(row, _) in pairs {
        input.extend_from_slice(&tokens[row * H..(row + 1) * H]);
    }
    input
}

/// Writes an expert's `values` (one `H` row per pair) into the `(row, slot)` cells of `out`.
fn scatter_rows(values: &[f32], pairs: &[(usize, usize)], out: &mut [f32]) {
    for (i, &(row, slot)) in pairs.iter().enumerate() {
        let at = (row * TOP_K + slot) * H;
        out[at..at + H].copy_from_slice(&values[i * H..(i + 1) * H]);
    }
}

/// Copies every role into owned boxes and builds the owned input of one expert.
fn prepare_owned(w: &Work, e: usize, pairs: &[(usize, usize)]) -> PreparedJob {
    let x = &w.bank[e];
    let input = gather_input(w.tokens, pairs);
    PreparedJob::new(
        ExpertFormats { gu: w.gu, down: w.down },
        ExpertBytes {
            gate: x.gate.clone().into_boxed_slice(),
            up: x.up.clone().into_boxed_slice(),
            down: x.down.clone().into_boxed_slice(),
        },
        input.into_boxed_slice(),
        pairs.len(),
    )
    .expect("owned job")
}

type Prepare = fn(&Work, usize, &[(usize, usize)]) -> PreparedJob;

/// Runs batches of 12 with a join between them and scatters every expert's rows into the output.
fn run_owned(pool: &mut CpuPool, w: &Work, out: &mut [f32], prepare: Prepare) {
    for batch in w.jobs.chunks(OLD_BATCH) {
        let prepared: Vec<PreparedJob> = batch.iter().map(|(e, pairs)| prepare(w, *e, pairs)).collect();
        let done = pool.start(prepared, 48 << 20).expect("start").join().expect("join");
        for (job, (_, pairs)) in done.into_iter().zip(batch) {
            scatter_rows(&job.into_values(), pairs, out);
        }
    }
}

/// The previous serve path: copy every role into owned boxes, build owned inputs, run batches of 12 with
/// a join between them, scatter every expert's rows into the output.
fn owned_path(pool: &mut CpuPool, w: &Work, out: &mut [f32]) {
    run_owned(pool, w, out, prepare_owned);
}

fn borrowed_path(pool: &mut DirectCpuPool, w: &Work, out: &mut [f32]) {
    let experts: Vec<BorrowedExpert<'_>> = w
        .jobs
        .iter()
        .map(|(e, pairs)| BorrowedExpert { gate: &w.bank[*e].gate, up: &w.bank[*e].up, down: &w.bank[*e].down, pairs })
        .collect();
    pool.compute_group(w.gu, w.down, &BorrowedGroup { tokens: w.tokens, experts: &experts, stride: TOP_K }, out)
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

/// The two pools the parity test runs the same groups through.
struct Pools {
    owned: CpuPool,
    direct: DirectCpuPool,
}

/// One routed group of the parity test: the formats, the bank and the shape of the routing.
struct Spec<'a> {
    gu: GateUpFormat,
    down: DownFormat,
    bank: &'a [Expert],
    rows: usize,
    share: usize,
}

/// The file-mapped source's prefetch phase reads only: the group computes the same bits.
fn prefetch_group(direct: &mut DirectCpuPool, w: &Work) {
    let refs: Vec<BorrowedExpert<'_>> = w
        .jobs
        .iter()
        .map(|(e, pairs)| BorrowedExpert { gate: &w.bank[*e].gate, up: &w.bank[*e].up, down: &w.bank[*e].down, pairs })
        .collect();
    direct.prefetch(w.gu, w.down, &refs).expect("prefetch");
}

fn assert_identical(a: &[f32], b: &[f32], s: &Spec) {
    let (gu, down, rows, share) = (s.gu, s.down, s.rows, s.share);
    let differing = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(differing, 0, "{gu:?} x {down:?} rows={rows} share={share}: {differing} floats differ");
}

/// Prints the digest of every output bit and checks that only the planned rows were written, all finite.
fn check_written(b: &[f32], jobs: &[Job], s: &Spec) {
    let (gu, down, rows, share) = (s.gu, s.down, s.rows, s.share);
    // A digest of every output bit: compared across builds to prove a kernel change bit-exact.
    let digest =
        b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3));
    eprintln!("DIGEST {gu:?} {down:?} rows={rows} share={share} {digest:016x}");
    let computed: usize = jobs.iter().map(|(_, p)| p.len()).sum();
    assert!(
        b.iter().filter(|v| v.is_finite()).count() == computed * H,
        "{gu:?} x {down:?}: only planned rows written, all finite"
    );
}

/// Routes one group, runs it through both paths and compares every output bit; false when nothing was planned.
fn check_group(pools: &mut Pools, rng: &mut Rng, s: &Spec) -> bool {
    let (ids, include) = route(rng, s.rows, s.bank.len(), s.share);
    let jobs = plan(&ids, &include);
    if jobs.is_empty() {
        return false;
    }
    let tokens: Vec<f32> = (0..s.rows * H).map(|_| rng.unit()).collect();
    let w = Work { gu: s.gu, down: s.down, bank: s.bank, tokens: &tokens, jobs: &jobs };
    // different sentinels: rows the plan leaves out must stay untouched by both paths
    let mut a = vec![f32::from_bits(0x7fc0_0001); s.rows * TOP_K * H];
    let mut b = vec![f32::from_bits(0x7fc0_0001); s.rows * TOP_K * H];
    owned_path(&mut pools.owned, &w, &mut a);
    if s.share != 100 {
        prefetch_group(&mut pools.direct, &w);
    }
    borrowed_path(&mut pools.direct, &w, &mut b);
    assert_identical(&a, &b, s);
    check_written(&b, &jobs, s);
    true
}

/// Every row count and CPU share of one format pair, on a small bank so rows share experts and batches of 12 are
/// crossed; returns the number of groups compared.
fn check_pair(pools: &mut Pools, rng: &mut Rng, (gu, down): (GateUpFormat, DownFormat)) -> usize {
    let bank = bank(rng, gu, down, 40);
    let mut groups = 0;
    for rows in [1usize, 2, 3, 4, 6, 8] {
        for share in [100usize, 50] {
            groups += usize::from(check_group(pools, rng, &Spec { gu, down, bank: &bank, rows, share }));
        }
    }
    groups
}

#[test]
fn borrowed_group_is_bit_identical_to_the_owned_batches() {
    let workers = std::env::var("PARITY_WORKERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut pools = Pools {
        owned: CpuPool::new(workers).expect("owned pool"),
        direct: DirectCpuPool::new(workers).expect("direct pool"),
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut groups = 0;
    for pair in PAIRS {
        groups += check_pair(&mut pools, &mut rng, pair);
    }
    eprintln!("bit-identical groups: {groups}");
}

/// The state a refused group must leave alone: the pool and the output.
struct Sink {
    direct: DirectCpuPool,
    out: Vec<f32>,
}

const BAD_FORMATS: (GateUpFormat, DownFormat) = (GateUpFormat::Iq3S, DownFormat::Iq4Nl);

fn expert<'a>(bank: &'a [Expert], i: usize, pairs: &'a [(usize, usize)]) -> BorrowedExpert<'a> {
    BorrowedExpert { gate: &bank[i].gate, up: &bank[i].up, down: &bank[i].down, pairs }
}

/// Runs a group of `experts` over `tokens` in format `gu` (the test's down format) and says whether it was refused.
fn refused(sink: &mut Sink, gu: GateUpFormat, tokens: &[f32], experts: &[BorrowedExpert]) -> bool {
    let group = BorrowedGroup { tokens, experts, stride: TOP_K };
    sink.direct.compute_group(gu, BAD_FORMATS.1, &group, &mut sink.out).is_err()
}

/// Duplicate pairs, rows out of range, slots beyond the stride and an empty group.
fn refuses_bad_pairs(sink: &mut Sink, bank: &[Expert], tokens: &[f32]) {
    let pairs_a = [(0usize, 1usize)];
    let duplicate = [(0usize, 1usize)];
    let out_of_rows = [(2usize, 0usize)];
    let wide_slot = [(0usize, TOP_K)];
    let (x, y) = (|pairs| expert(bank, 0, pairs), |pairs| expert(bank, 1, pairs));
    for experts in [vec![x(&pairs_a), y(&duplicate)], vec![x(&out_of_rows)], vec![x(&wide_slot)], vec![]] {
        assert!(refused(sink, BAD_FORMATS.0, tokens, &experts));
    }
}

/// A gate matrix one byte short, and a group of another gate/up format than its bytes.
fn refuses_short_gate_and_wrong_format(sink: &mut Sink, bank: &[Expert], tokens: &[f32]) {
    let pairs_a = [(0usize, 1usize)];
    let short = BorrowedExpert { gate: &bank[0].gate[1..], up: &bank[0].up, down: &bank[0].down, pairs: &pairs_a };
    assert!(refused(sink, BAD_FORMATS.0, tokens, &[short]));
    let wrong_format = [expert(bank, 0, &pairs_a)];
    assert!(refused(sink, GateUpFormat::Iq3Xxs, tokens, &wrong_format));
}

fn refuses_nan_tokens(sink: &mut Sink, bank: &[Expert], tokens: &[f32]) {
    let pairs_a = [(0usize, 1usize)];
    let wrong_format = [expert(bank, 0, &pairs_a)];
    let mut nan = tokens.to_vec();
    nan[5] = f32::NAN;
    assert!(refused(sink, BAD_FORMATS.0, &nan, &wrong_format));
}

fn serves_good_group(sink: &mut Sink, bank: &[Expert], tokens: &[f32]) {
    let pairs_a = [(0usize, 1usize)];
    let good = [expert(bank, 0, &pairs_a)];
    let group = BorrowedGroup { tokens, experts: &good, stride: TOP_K };
    sink.direct.compute_group(BAD_FORMATS.0, BAD_FORMATS.1, &group, &mut sink.out).expect("good group");
    assert!(sink.out[H..2 * H].iter().all(|v| v.is_finite()));
}

#[test]
fn borrowed_group_refuses_bad_shapes_without_touching_out() {
    let (gu, down) = BAD_FORMATS;
    let mut sink = Sink { direct: DirectCpuPool::new(2).expect("direct pool"), out: vec![-3.0f32; 2 * TOP_K * H] };
    let bank = bank(&mut Rng(7), gu, down, 2);
    let tokens = vec![0.25f32; 2 * H];
    refuses_bad_pairs(&mut sink, &bank, &tokens);
    refuses_short_gate_and_wrong_format(&mut sink, &bank, &tokens);
    refuses_nan_tokens(&mut sink, &bank, &tokens);
    assert!(sink.out.iter().all(|&v| v == -3.0), "a refused group writes nothing");
    // and the pool still serves a good group afterwards
    serves_good_group(&mut sink, &bank, &tokens);
}

/// The previous runtime prepare step per expert also copied each role out of the source (`block`) and
/// scanned every block header (`encoded_finite`) before `PreparedJob::new` copied them again.
fn prepare_source_copy(w: &Work, e: usize, pairs: &[(usize, usize)]) -> PreparedJob {
    let (_, gb) = gate_up_block(w.gu);
    let (_, db) = down_block(w.down);
    let scan = |bytes: &[u8], block: usize| {
        bytes.chunks_exact(block).all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
    };
    let x = &w.bank[e];
    let (g, u, d) =
        (x.gate.clone().into_boxed_slice(), x.up.clone().into_boxed_slice(), x.down.clone().into_boxed_slice());
    assert!(scan(&g, gb) && scan(&u, gb) && scan(&d, db));
    let input = gather_input(w.tokens, pairs);
    let formats = ExpertFormats { gu: w.gu, down: w.down };
    PreparedJob::new(formats, ExpertBytes { gate: g, up: u, down: d }, input.into_boxed_slice(), pairs.len())
        .expect("owned job")
}

fn owned_path_with_source_copy(pool: &mut CpuPool, w: &Work, out: &mut [f32]) {
    run_owned(pool, w, out, prepare_source_copy);
}

/// Model-free cost of one decode round's CPU share: 48 groups of `GROUP_ROWS` rows, `GROUP_SHARE`% of the
/// entries on the CPU, experts drawn from a bank larger than the LLC. Same workers for both paths.
#[test]
#[ignore = "benchmark; prints the cost of both group paths"]
fn group_path_cost() {
    bench::run();
}

#[path = "borrowed_group_parity/bench.rs"]
mod bench;
