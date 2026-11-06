//! The model-free cost bench of `borrowed_group_parity` (`group_path_cost`): its arms, its groups and its report line.
use super::*;

/// The previous runtime prepare step per expert also copied each role out of the source (`block`) and
/// scanned every block header (`encoded_finite`) before `PreparedJob::new` copied them again.
pub(super) fn copied_job(
    gu: GateUpFormat,
    down: DownFormat,
    x: &Expert,
    tokens: &[f32],
    pairs: &[(usize, usize)],
) -> PreparedJob {
    let (_, gb) = gate_up_block(gu);
    let (_, db) = down_block(down);
    let scan = |bytes: &[u8], block: usize| {
        bytes.chunks_exact(block).all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
    };
    let (g, u, d) =
        (x.gate.clone().into_boxed_slice(), x.up.clone().into_boxed_slice(), x.down.clone().into_boxed_slice());
    assert!(scan(&g, gb) && scan(&u, gb) && scan(&d, db));
    PreparedJob::new(gu, down, g, u, d, gather_input(tokens, pairs), pairs.len()).expect("owned job")
}

pub(super) fn owned_path_with_source_copy(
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
            batch.iter().map(|(e, pairs)| copied_job(gu, down, &bank[*e], tokens, pairs)).collect();
        run_and_scatter(pool, prepared, batch, out);
    }
}

/// One decode round's worth of work: the token rows and the planned experts of each group.
pub(super) type Groups = Vec<(Vec<f32>, Vec<(usize, Vec<(usize, usize)>)>)>;

/// The knobs of the cost bench (environment variables, with the defaults of the serve shape).
pub(super) struct CostShape {
    pub(super) workers: i32,
    pub(super) rows: usize,
    pub(super) share: usize,
    pub(super) rounds: usize,
}

pub(super) fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// 48 groups per round of `rows` rows each, experts drawn from the bank.
pub(super) fn cost_groups(rng: &mut Rng, bank: &[Expert], shape: &CostShape) -> Groups {
    (0..48 * shape.rounds)
        .map(|_| {
            let (ids, include) = route(rng, shape.rows, bank.len(), shape.share);
            ((0..shape.rows * H).map(|_| rng.unit()).collect(), plan(&ids, &include))
        })
        .collect()
}

/// Wall milliseconds of every group through one arm of the bench.
pub(super) fn time_arm(
    arm: &str,
    pools: (&mut CpuPool, &mut DirectCpuPool),
    (gu, down): (GateUpFormat, DownFormat),
    bank: &[Expert],
    groups: &Groups,
    out: &mut [f32],
) -> f64 {
    let (owned, direct) = pools;
    let started = Instant::now();
    for (tokens, jobs) in groups {
        match arm {
            "borrowed" => borrowed_path(direct, gu, down, bank, tokens, jobs, out),
            "owned" => owned_path(owned, gu, down, bank, tokens, jobs, out),
            _ => owned_path_with_source_copy(owned, gu, down, bank, tokens, jobs, out),
        }
    }
    started.elapsed().as_secs_f64() * 1e3
}

pub(super) fn report_arm(arm: &str, shape: &CostShape, (experts, groups): (usize, usize), ms: f64, x: &Expert) {
    let gb = experts as f64 * (x.gate.len() * 2 + x.down.len()) as f64 / 1e9;
    eprintln!(
        "BENCH {arm:>18}: workers={} rows={} share={}% {:.2} experts/group, {:.2} ms/round (48 groups), \
         {:.1} GB/s of expert bytes",
        shape.workers,
        shape.rows,
        shape.share,
        experts as f64 / groups as f64,
        ms / shape.rounds as f64,
        gb / (ms / 1e3)
    );
}
