//! GPU test helpers that run the Original score scan and the late fast scan on the same scores, the benchmark case
//! table with its synthetic score generator, and the top-k variants (ref, fast, wide, sample, cluster) that are timed.

use super::{
    A, BenchRig, CAP, Context, DeviceBuffer, KernelArguments, Rng, Run, SCORE_SCAN_FAST, SelectionRig, TOPK_FAST,
    TOPK_SAMPLE, TOPK_WIDE, TOPK_WIDE_FAILED, download, f32_raw, handle, step_bytes, topk_args, upload,
};
use crate::ple_batch_ffi::{ClusterShape, LinearLaunch};

/// The Original's score scan and the late fast scan over the same scores; returns both status buffers.
pub(super) fn scan_both<'c>(
    rig: &SelectionRig<'c>,
    (bad, steps_d): (&[f32], &DeviceBuffer<'_>),
    (p0, rows): (usize, usize),
) -> (DeviceBuffer<'c>, DeviceBuffer<'c>) {
    let (context, stream, max_blocks) = (rig.context, rig.stream, rig.max_blocks);
    let reach = (p0 + rows) / 4 + 1;
    let ad = |b: &DeviceBuffer<'_>| A::Address(handle(b));
    let bad_d = upload(context, &f32_raw(bad));
    let (st_o, st_n) = (upload(context, &[0u8; 16]), upload(context, &[0u8; 16]));
    let guard = context.enter().expect("enter");
    let old = vec![ad(&bad_d), ad(steps_d), A::I32(rows as i32), A::I64(max_blocks as i64), ad(&st_o), A::U32(1)];
    let mut so = KernelArguments::new(old);
    rig.index
        .launch(0, LinearLaunch::new((rows * max_blocks).div_ceil(256) as u32, 256, stream), &mut so)
        .expect("old scan");
    let mut new = vec![ad(&bad_d), ad(steps_d), A::I32(rows as i32), A::I64(max_blocks as i64)];
    new.extend([A::I64(reach as i64), ad(&st_n), A::U32(1)]);
    let mut sn = KernelArguments::new(new);
    let grid = (rows * reach).div_ceil(256) as u32;
    rig.late.launch(SCORE_SCAN_FAST, LinearLaunch::new(grid, 256, stream), &mut sn).expect("new scan");
    context.driver.api.synchronize().expect("sync");
    guard.finish().expect("finish");
    (st_o, st_n)
}

/// (first position, rows, style, label): style 0 uniform, 1 sixteen tied levels, 2 all equal, 3 heavy tail (relu-sum
/// like).
pub(super) fn bench_cases() -> [(usize, usize, u8, &'static str); 24] {
    [
        (100, 4, 3, "decode"),
        (2_040, 4, 3, "decode"),
        (2_049, 5, 1, "decode"),
        (3_000, 4, 3, "decode"),
        (9_999, 3, 2, "decode"),
        (2_040, 256, 3, "prompt"),
        (8_000, 256, 3, "prompt"),
        (24_000, 256, 3, "prompt"),
        (48_000, 256, 3, "prompt"),
        (70_000, 256, 3, "prompt"),
        (100_003, 256, 0, "prompt"),
        (100_003, 256, 3, "prompt"),
        (180_000, 256, 0, "prompt"),
        (180_000, 256, 3, "prompt"),
        (180_000, 256, 1, "prompt"),
        (245_000, 256, 3, "prompt"),
        (245_000, 256, 2, "prompt"),
        (131_072, 1, 3, "decode"),
        (131_072, 4, 3, "decode"),
        (245_000, 1, 3, "decode"),
        (245_000, 4, 3, "decode"),
        (245_000, 5, 0, "decode"),
        (245_000, 4, 1, "decode"),
        (261_500, 4, 2, "decode"),
    ]
}

/// Block scores of `rows` rows from position `p0` in `style` (0 uniform, 1 sixteen tied levels, 2 all equal, 3 heavy
/// tail).
pub(super) fn bench_scores(rng: &mut Rng, max_blocks: usize, (p0, rows, style): (usize, usize, u8)) -> Vec<f32> {
    let mut scores = vec![0f32; rows * max_blocks];
    for r in 0..rows {
        let n_bid = (p0 + r + 1) / 4;
        for b in 0..=n_bid.min(max_blocks - 1) {
            let u = (rng.next() % 1_000_003) as f32 / 1_000_003.0;
            scores[r * max_blocks + b] = match style {
                0 => u * 1000.0,
                1 => ((rng.next() % 16) as f32) * 0.5 * (!rng.next().is_multiple_of(3) as u32 as f32),
                2 => 0.0,
                _ => {
                    (-(u.max(1e-6)).ln()) * 40.0 * (!rng.next().is_multiple_of(4) as u32 as f32)
                        + ((b % 977) as f32) * 0.01
                }
            };
        }
        if style != 2 && (p0 + r + 1) % 4 != 0 {
            scores[r * max_blocks + n_bid] += 1e9;
        }
    }
    scores
}

/// One runner per variant: (name, closure launching it once).
pub(super) fn topk_variants<'a>(rig: &'a BenchRig<'a>, n: u32) -> Vec<(&'static str, Run<'a>)> {
    let (select, late, cluster, stream) = (&rig.select, &rig.late, &rig.cluster, rig.stream);
    let smem = crate::qsa_cluster::dynamic_smem(rig.max_blocks);
    vec![
        ("ref", Box::new(move |a| select.launch(0, LinearLaunch::new(n, 256, stream), a).expect("ref"))),
        ("fast", Box::new(move |a| late.launch(TOPK_FAST, LinearLaunch::new(n, 256, stream), a).expect("fast"))),
        ("wide", Box::new(move |a| late.launch(TOPK_WIDE, LinearLaunch::new(n, 1024, stream), a).expect("wide"))),
        (
            "sample+failed",
            Box::new(move |a| {
                late.launch(TOPK_SAMPLE, LinearLaunch::new(n, 1024, stream), a).expect("sample");
                late.launch(TOPK_WIDE_FAILED, LinearLaunch::new(n, 1024, stream), a).expect("failed");
            }),
        ),
        (
            "cluster",
            Box::new(move |a| {
                cluster
                    .launch_cluster(
                        crate::qsa_cluster::TOPK_CLUSTER,
                        ClusterShape::new([8, n], 1024, 8, smem),
                        stream,
                        a,
                    )
                    .expect("cluster")
            }),
        ),
    ]
}

pub(super) fn bench_case(
    rig: &BenchRig<'_>,
    rng: &mut Rng,
    case: usize,
    (p0, rows, style, label): (usize, usize, u8, &str),
) {
    let context = rig.context;
    let steps = step_bytes(p0, rows);
    let scores = bench_scores(rng, rig.max_blocks, (p0, rows, style));
    let scores_d = upload(context, &f32_raw(&scores));
    let steps_d = upload(context, &steps);
    let out_len = rows * CAP * 4;
    let variants = topk_variants(rig, rows as u32);
    let mut reference: Option<Vec<u8>> = None;
    let mut line = format!("QSA-TOPK-BENCH case {case} {label} p0={p0} rows={rows} style={style}:");
    for (name, run) in &variants {
        if *name == "cluster" && rows > 16 {
            continue; // the decode kernel (the upstream dispatch uses it for at most 16 queries)
        }
        let (got, us) = time_variant(rig, run, (&scores_d, &steps_d), out_len);
        match_reference(&mut reference, got, (case, p0, rows, style), name);
        line.push_str(&format!(" {name} {us:.1} us;"));
    }
    eprintln!("{line} ids equal");
}

/// The first variant's ids are the reference; every later variant must write the same ids.
fn match_reference(
    reference: &mut Option<Vec<u8>>,
    got: Vec<u8>,
    (case, p0, rows, style): (usize, usize, usize, u8),
    name: &str,
) {
    match reference {
        None => *reference = Some(got),
        Some(r) => {
            assert!(*r == got, "case {case} (p0 {p0}, rows {rows}, style {style}): {name} ids differ from the original")
        }
    }
}

/// Runs one variant warm, then 20 launches drained once; returns the ids it wrote and the per-launch microseconds.
pub(super) fn time_variant(
    rig: &BenchRig<'_>,
    run: &Run<'_>,
    inputs: (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    out_len: usize,
) -> (Vec<u8>, f64) {
    let (context, reps) = (rig.context, 20);
    let ids = upload(context, &vec![0xffu8; out_len]);
    let mut a = topk_args(rig.max_blocks, inputs, &ids);
    let guard = context.enter().expect("enter");
    // the sample kernel flags its failures in a module global that persists: clear by running sample first inside run
    run(&mut a);
    context.driver.api.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        run(&mut a);
    }
    context.driver.api.synchronize().expect("sync");
    let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
    guard.finish().expect("finish");
    (download(&ids, out_len), us)
}

/// Random pooled, dead and query vectors and the steps of one `(pos, nq)` shape, uploaded in that order.
pub(super) fn decode_inputs<'c>(
    context: &'c Context<'c>,
    rng: &mut Rng,
    max_blocks: usize,
    (pos, nq): (usize, usize),
) -> [DeviceBuffer<'c>; 4] {
    let mut random =
        |n: usize| -> Vec<f32> { (0..n).map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 1000.0).collect() };
    let pooled = random((max_blocks + 1) * 128);
    let dead = random(128);
    let qidx = random(nq * 4 * 128);
    let steps = step_bytes(pos, nq);
    [
        upload(context, &f32_raw(&pooled)),
        upload(context, &f32_raw(&dead)),
        upload(context, &f32_raw(&qidx)),
        upload(context, &steps),
    ]
}
