//! Model-free GPU proof of `qsa_late.cu` at real size: `leleka_qsa_topk_fast` writes the same ids (same order, same unwritten
//! tail) as the Original's `qsa_topk_ref`, and `leleka_qsa_score_scan_fast` raises the same flag as `qsa_score_scan`, for
//! rows at positions up to 262,000 with continuous, heavily tied, all-equal and non-finite scores.
//! Enable with `LELEKA_QSA_LATE_GPU=yes` (needs a CUDA device; no model).
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{Context, DeviceBuffer, Driver};

const ENABLE: &str = "LELEKA_QSA_LATE_GPU";
const CAP: usize = 2051;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
fn upload<'c>(context: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut b = context.allocate(bytes.len().max(16).next_multiple_of(16)).expect("alloc");
    let mut padded = bytes.to_vec();
    padded.resize(b.len(), 0);
    b.copy_from(&padded).expect("upload");
    b
}
fn download(b: &DeviceBuffer<'_>, n: usize) -> Vec<u8> {
    b.copy_to_owned(b.len()).expect("download")[..n].to_vec()
}

/// Opens the device with a 6 GiB budget and runs `body(context, stream, max_blocks)` on the workspace stream.
fn with_gpu(body: impl FnOnce(&Context<'_>, usize, usize)) {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let max_blocks = crate::serving_context::geometry().max_blocks();
    body(&context, stream, max_blocks);
}

fn handle(b: &DeviceBuffer<'_>) -> crate::ffi::BufferHandle {
    b.handle.expect("handle")
}

/// The per-row step words: position, position + 1, the block count and the clamped selection width.
fn step_bytes(p0: usize, rows: usize) -> Vec<u8> {
    let mut steps = Vec::new();
    for r in 0..rows {
        let pos = p0 + r;
        for x in [pos, pos + 1, (pos + 1) / 4, (pos + 1).min(CAP)] {
            steps.extend_from_slice(&(x as i32).to_le_bytes());
        }
    }
    steps
}

fn f32_raw(values: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    values.iter().for_each(|v| raw.extend_from_slice(&v.to_le_bytes()));
    raw
}

/// The top-k arguments over `scores`/`steps` writing `ids`.
fn topk_args(
    max_blocks: usize,
    (scores, steps): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    ids: &DeviceBuffer<'_>,
) -> KernelArguments {
    KernelArguments::new(vec![
        A::Address(handle(scores)),
        A::Address(handle(steps)),
        A::I64(max_blocks as i64),
        A::I64(CAP as i64),
        A::Address(handle(ids)),
    ])
}

// ---------------------------------------------------------------------------------------------- selection kernels

/// The modules of the selection proof: the Original's top-k and score scan, and the late kernels.
struct SelectionRig<'a> {
    context: &'a Context<'a>,
    stream: usize,
    max_blocks: usize,
    select: KernelModule,
    index: KernelModule,
    late: KernelModule,
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn selection_kernels_equal_the_originals_at_long_positions() {
    with_gpu(|context, stream, max_blocks| {
        let guard = context.enter().expect("enter");
        let select =
            KernelModule::load(include_bytes!("qsa_prompt_select.ptx"), &[c"qsa_topk_ref"]).expect("select module");
        let index =
            KernelModule::load(include_bytes!("qsa_prompt_indexer.ptx"), &[c"qsa_score_scan"]).expect("index module");
        let late = KernelModule::load(PTX, ENTRIES).expect("late module");
        guard.finish().expect("finish");
        let mut rng = Rng(0x243f6a8885a308d3);
        let rig = SelectionRig { context, stream, max_blocks, select, index, late };
        // (first position of the tile, rows, score style)
        let cases: [(usize, usize, u8); 9] = [
            (180_000, 256, 0), // continuous
            (180_000, 256, 1), // 16 levels, zeros and ties everywhere
            (100_003, 64, 2),  // all equal
            (261_000, 128, 1),
            (5_000, 64, 0),
            (2_040, 64, 1), // the identity branch (n_kv <= width) for the first rows, selection after
            (100, 32, 0),   // identity everywhere
            (3_999, 40, 2), // n_kv = 4 * n_bid on some rows (empty last block)
            (65_536, 100, 1),
        ];
        for (case, c) in cases.into_iter().enumerate() {
            selection_case(&rig, &mut rng, case, c);
        }
    });
}

/// Block scores of `rows` rows from position `p0` in `style` (0 continuous, 1 sixteen tied levels, 2 all equal).
fn selection_scores(rng: &mut Rng, max_blocks: usize, (p0, rows, style): (usize, usize, u8)) -> Vec<f32> {
    let mut scores = vec![0f32; rows * max_blocks];
    for r in 0..rows {
        let n_bid = (p0 + r + 1) / 4;
        for b in 0..=n_bid.min(max_blocks - 1) {
            let v = match style {
                0 => (rng.next() % 1_000_003) as f32 / 1000.0,
                1 => ((rng.next() % 16) as f32) * 0.5 * ((rng.next() % 3 != 0) as u32 as f32),
                _ => 0.0,
            };
            scores[r * max_blocks + b] = v;
        }
        if style == 1 || style == 0 {
            // the tail block of the real scorer: +1e9 when it is partly filled
            if (p0 + r + 1) % 4 != 0 {
                scores[r * max_blocks + n_bid] += 1e9;
            }
        }
    }
    scores
}

fn selection_case(rig: &SelectionRig<'_>, rng: &mut Rng, case: usize, c @ (p0, rows, _): (usize, usize, u8)) {
    let steps = step_bytes(p0, rows);
    let scores = selection_scores(rng, rig.max_blocks, c);
    let scores_d = upload(rig.context, &f32_raw(&scores));
    let steps_d = upload(rig.context, &steps);
    topk_matches_original(rig, (&scores_d, &steps_d), (case, c));
    scan_flags_match_original(rig, (&scores, &steps_d), (case, p0, rows));
}

/// `leleka_qsa_topk_fast` writes the same ids as `qsa_topk_ref`.
fn topk_matches_original(
    rig: &SelectionRig<'_>,
    inputs: (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    (case, (p0, rows, style)): (usize, (usize, usize, u8)),
) {
    let (context, stream) = (rig.context, rig.stream);
    let out_len = rows * CAP * 4;
    let ids_o = upload(context, &vec![0xffu8; out_len]);
    let ids_n = upload(context, &vec![0xffu8; out_len]);
    let guard = context.enter().expect("enter");
    let mut a_old = topk_args(rig.max_blocks, inputs, &ids_o);
    let mut a_new = topk_args(rig.max_blocks, inputs, &ids_n);
    let t0 = std::time::Instant::now();
    rig.select.launch(0, rows as u32, 256, stream, &mut a_old).expect("old topk");
    context.driver.api.synchronize().expect("sync");
    let old_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = std::time::Instant::now();
    rig.late.launch(TOPK_FAST, rows as u32, 256, stream, &mut a_new).expect("new topk");
    context.driver.api.synchronize().expect("sync");
    let new_ms = t1.elapsed().as_secs_f64() * 1e3;
    guard.finish().expect("finish");
    let (o, n) = (download(&ids_o, out_len), download(&ids_n, out_len));
    assert!(o == n, "case {case} (p0 {p0}, rows {rows}, style {style}): ids differ");
    eprintln!(
        "QSA-LATE topk case {case} p0={p0} rows={rows} style={style}: ids equal ({} bytes); original {old_ms:.3} ms, fast {new_ms:.3} ms",
        out_len
    );
}

/// The score scan: a clean tile, then a NaN inside a row's blocks, then a NaN beyond its last block.
fn scan_flags_match_original(
    rig: &SelectionRig<'_>,
    (scores, steps_d): (&[f32], &DeviceBuffer<'_>),
    (case, p0, rows): (usize, usize, usize),
) {
    for variant in 0..3 {
        let bad = scores_with_variant(scores, rig.max_blocks, (p0, rows), variant);
        let (st_o, st_n) = scan_both(rig, (&bad, steps_d), (p0, rows));
        assert_eq!(download(&st_o, 8), download(&st_n, 8), "case {case} variant {variant}: scan flags");
        if variant == 1 {
            assert_ne!(download(&st_n, 8)[4..8], [0, 0, 0, 0], "a NaN inside the blocks must raise the flag");
        }
    }
}

/// `scores` with a NaN inside a row's blocks (variant 1) or an infinity beyond a row's last block (variant 2).
fn scores_with_variant(scores: &[f32], max_blocks: usize, (p0, rows): (usize, usize), variant: usize) -> Vec<f32> {
    let mut bad = scores.to_vec();
    match variant {
        1 => bad[(rows / 2) * max_blocks + ((p0 + rows / 2 + 1) / 4) / 2] = f32::NAN,
        2 => {
            let row = rows - 1;
            let n_bid = (p0 + row + 1) / 4;
            if n_bid + 1 < max_blocks {
                bad[row * max_blocks + n_bid + 1] = f32::INFINITY;
            }
        }
        _ => {}
    }
    bad
}

/// The Original's score scan and the late fast scan over the same scores; returns both status buffers.
fn scan_both<'c>(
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
    rig.index.launch(0, (rows * max_blocks).div_ceil(256) as u32, 256, stream, &mut so).expect("old scan");
    let mut new = vec![ad(&bad_d), ad(steps_d), A::I32(rows as i32), A::I64(max_blocks as i64)];
    new.extend([A::I64(reach as i64), ad(&st_n), A::U32(1)]);
    let mut sn = KernelArguments::new(new);
    let grid = (rows * reach).div_ceil(256) as u32;
    rig.late.launch(SCORE_SCAN_FAST, grid, 256, stream, &mut sn).expect("new scan");
    context.driver.api.synchronize().expect("sync");
    guard.finish().expect("finish");
    (st_o, st_n)
}

// ---------------------------------------------------------------------------------------------- top-k variants

/// The Original's top-k, the late variants and the decode cluster kernel.
struct BenchRig<'a> {
    context: &'a Context<'a>,
    stream: usize,
    max_blocks: usize,
    select: KernelModule,
    late: KernelModule,
    cluster: KernelModule,
}

type Run<'a> = Box<dyn Fn(&mut KernelArguments) + 'a>;

/// Row 2.5: every top-k variant (`leleka_qsa_topk_fast`, `_wide`, `_sample` + `_wide_failed`, and the decode cluster kernel) writes the
/// same ids as the Original's `qsa_topk_ref` (the whole output, tail included), on prompt-shaped tiles (256 rows) and decode-shaped
/// calls (1..5 rows) at positions up to 262,000, with continuous, heavy-tailed, tied and all-equal scores; and the per-launch time of
/// each variant (warm, 20 launches drained once) is printed as `QSA-TOPK-BENCH`.
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn topk_variants_equal_the_original_and_are_timed() {
    with_gpu(|context, stream, max_blocks| {
        let guard = context.enter().expect("enter");
        let select =
            KernelModule::load(include_bytes!("qsa_prompt_select.ptx"), &[c"qsa_topk_ref"]).expect("select module");
        let late = KernelModule::load(PTX, ENTRIES).expect("late module");
        let cluster = KernelModule::load(crate::qsa_cluster::PTX, crate::qsa_cluster::ENTRIES).expect("cluster module");
        guard.finish().expect("finish");
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let rig = BenchRig { context, stream, max_blocks, select, late, cluster };
        let cases = bench_cases();
        for (case, c) in cases.into_iter().enumerate() {
            bench_case(&rig, &mut rng, case, c);
        }
    });
}

/// (first position, rows, style, label): style 0 uniform, 1 sixteen tied levels, 2 all equal, 3 heavy tail (relu-sum
/// like).
fn bench_cases() -> [(usize, usize, u8, &'static str); 24] {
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
fn bench_scores(rng: &mut Rng, max_blocks: usize, (p0, rows, style): (usize, usize, u8)) -> Vec<f32> {
    let mut scores = vec![0f32; rows * max_blocks];
    for r in 0..rows {
        let n_bid = (p0 + r + 1) / 4;
        for b in 0..=n_bid.min(max_blocks - 1) {
            let u = (rng.next() % 1_000_003) as f32 / 1_000_003.0;
            scores[r * max_blocks + b] = match style {
                0 => u * 1000.0,
                1 => ((rng.next() % 16) as f32) * 0.5 * ((rng.next() % 3 != 0) as u32 as f32),
                2 => 0.0,
                _ => (-(u.max(1e-6)).ln()) * 40.0 * ((rng.next() % 4 != 0) as u32 as f32) + ((b % 977) as f32) * 0.01,
            };
        }
        if style != 2 && (p0 + r + 1) % 4 != 0 {
            scores[r * max_blocks + n_bid] += 1e9;
        }
    }
    scores
}

/// One runner per variant: (name, closure launching it once).
fn topk_variants<'a>(rig: &'a BenchRig<'a>, n: u32) -> Vec<(&'static str, Run<'a>)> {
    let (select, late, cluster, stream) = (&rig.select, &rig.late, &rig.cluster, rig.stream);
    let smem = crate::qsa_cluster::dynamic_smem(rig.max_blocks);
    vec![
        ("ref", Box::new(move |a| select.launch(0, n, 256, stream, a).expect("ref"))),
        ("fast", Box::new(move |a| late.launch(TOPK_FAST, n, 256, stream, a).expect("fast"))),
        ("wide", Box::new(move |a| late.launch(TOPK_WIDE, n, 1024, stream, a).expect("wide"))),
        (
            "sample+failed",
            Box::new(move |a| {
                late.launch(TOPK_SAMPLE, n, 1024, stream, a).expect("sample");
                late.launch(TOPK_WIDE_FAILED, n, 1024, stream, a).expect("failed");
            }),
        ),
        (
            "cluster",
            Box::new(move |a| {
                cluster
                    .launch_cluster(crate::qsa_cluster::TOPK_CLUSTER, [8, n], 1024, 8, smem, stream, a)
                    .expect("cluster")
            }),
        ),
    ]
}

fn bench_case(rig: &BenchRig<'_>, rng: &mut Rng, case: usize, (p0, rows, style, label): (usize, usize, u8, &str)) {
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
        match &reference {
            None => reference = Some(got),
            Some(r) => assert!(
                *r == got,
                "case {case} (p0 {p0}, rows {rows}, style {style}): {name} ids differ from the original"
            ),
        }
        line.push_str(&format!(" {name} {us:.1} us;"));
    }
    eprintln!("{line} ids equal");
}

/// Runs one variant warm, then 20 launches drained once; returns the ids it wrote and the per-launch microseconds.
fn time_variant(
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

// ---------------------------------------------------------------------------------------------- decode scores

/// Timing only (row 2.5 follow-up): the decode window's block scores (`qsa_decode_scores`, the Original's multi-query kernel, 256 CTAs) next to its
/// top-k at the same shape, to see what the select costs per QSA layer at depth. Prints `QSA-DECODE-SCORES`.
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn decode_scores_are_timed_next_to_the_topk() {
    with_gpu(|context, stream, max_blocks| {
        let guard = context.enter().expect("enter");
        let select =
            KernelModule::load(include_bytes!("qsa_prompt_select.ptx"), &[c"qsa_decode_scores", c"qsa_topk_ref"])
                .expect("select module");
        guard.finish().expect("finish");
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for (pos, nq) in [(131_072usize, 4usize), (245_000, 1), (245_000, 4), (245_000, 5)] {
            time_scores_and_topk(context, (&select, stream, max_blocks), &mut rng, (pos, nq));
        }
    });
}

/// Random pooled, dead and query vectors and the steps of one `(pos, nq)` shape, uploaded in that order.
fn decode_inputs<'c>(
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

/// Times the decode scores kernel and the top-k at one `(pos, nq)` shape, 20 warm launches each.
fn time_scores_and_topk(
    context: &Context<'_>,
    (select, stream, max_blocks): (&KernelModule, usize, usize),
    rng: &mut Rng,
    (pos, nq): (usize, usize),
) {
    let n_bid_max = (pos + nq) / 4;
    let [pooled_d, dead_d, qidx_d, steps_d] = decode_inputs(context, rng, max_blocks, (pos, nq));
    let scores_d = upload(context, &vec![0u8; nq * max_blocks * 4]);
    let ids_d = upload(context, &vec![0xffu8; nq * CAP * 4]);
    let guard = context.enter().expect("enter");
    let ad = |b: &DeviceBuffer<'_>| A::Address(handle(b));
    let (nq_arg, blocks_arg) = (A::I32(nq as i32), A::I64(max_blocks as i64));
    let mut sa: Vec<A> = [&pooled_d, &dead_d, &qidx_d, &steps_d].into_iter().map(|b| ad(b)).collect();
    sa.extend([nq_arg, blocks_arg, ad(&scores_d)]);
    let mut sa = KernelArguments::new(sa);
    let scores_us = time_warm(context, &mut || select.launch(0, 256, 256, stream, &mut sa).expect("scores"));
    let mut ta = topk_args(max_blocks, (&scores_d, &steps_d), &ids_d);
    let topk_us = time_warm(context, &mut || select.launch(1, nq as u32, 256, stream, &mut ta).expect("topk"));
    guard.finish().expect("finish");
    eprintln!(
        "QSA-DECODE-SCORES pos={pos} nq={nq} n_bid={n_bid_max}: qsa_decode_scores {scores_us:.1} us, qsa_topk_ref {topk_us:.1} us (per layer, warm)"
    );
}

/// One warm-up run, then 20 timed runs drained once; microseconds per run.
fn time_warm(context: &Context<'_>, run: &mut dyn FnMut()) -> f64 {
    run();
    context.driver.api.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        run();
    }
    context.driver.api.synchronize().expect("sync");
    t0.elapsed().as_secs_f64() * 1e6 / 20.0
}
