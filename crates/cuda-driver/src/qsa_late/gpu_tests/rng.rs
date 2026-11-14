//! Shared fixtures of the QSA late-kernel GPU tests: a xorshift Rng, device upload/download, with_gpu setup,
//! synthetic block scores and step words, and the checks of the fast top-k and score scan against the Original kernels.

use super::{A, CAP, Context, DeviceBuffer, Driver, ENABLE, KernelArguments, Rng, SelectionRig, TOPK_FAST, scan_both};
use crate::ple_batch_ffi::LinearLaunch;

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
pub(super) fn upload<'c>(context: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut b = context.allocate(bytes.len().max(16).next_multiple_of(16)).expect("alloc");
    let mut padded = bytes.to_vec();
    padded.resize(b.len(), 0);
    b.copy_from(&padded).expect("upload");
    b
}
pub(super) fn download(b: &DeviceBuffer<'_>, n: usize) -> Vec<u8> {
    b.copy_to_owned(b.len()).expect("download")[..n].to_vec()
}

/// Opens the device with a 6 GiB budget and runs `body(context, stream, max_blocks)` on the workspace stream.
pub(super) fn with_gpu(body: impl FnOnce(&Context<'_>, usize, usize)) {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let max_blocks = crate::serving_context::geometry().max_blocks();
    body(&context, stream, max_blocks);
}

pub(super) fn handle(b: &DeviceBuffer<'_>) -> crate::ffi::BufferHandle {
    b.handle.expect("handle")
}

/// The per-row step words: position, position + 1, the block count and the clamped selection width.
pub(super) fn step_bytes(p0: usize, rows: usize) -> Vec<u8> {
    let mut steps = Vec::new();
    for r in 0..rows {
        let pos = p0 + r;
        for x in [pos, pos + 1, (pos + 1) / 4, (pos + 1).min(CAP)] {
            steps.extend_from_slice(&(x as i32).to_le_bytes());
        }
    }
    steps
}

pub(super) fn f32_raw(values: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    values.iter().for_each(|v| raw.extend_from_slice(&v.to_le_bytes()));
    raw
}

/// The top-k arguments over `scores`/`steps` writing `ids`.
pub(super) fn topk_args(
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

/// Block scores of `rows` rows from position `p0` in `style` (0 continuous, 1 sixteen tied levels, 2 all equal).
pub(super) fn selection_scores(rng: &mut Rng, max_blocks: usize, (p0, rows, style): (usize, usize, u8)) -> Vec<f32> {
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

pub(super) fn selection_case(
    rig: &SelectionRig<'_>,
    rng: &mut Rng,
    case: usize,
    c @ (p0, rows, _): (usize, usize, u8),
) {
    let steps = step_bytes(p0, rows);
    let scores = selection_scores(rng, rig.max_blocks, c);
    let scores_d = upload(rig.context, &f32_raw(&scores));
    let steps_d = upload(rig.context, &steps);
    topk_matches_original(rig, (&scores_d, &steps_d), (case, c));
    scan_flags_match_original(rig, (&scores, &steps_d), (case, p0, rows));
}

/// `leleka_qsa_topk_fast` writes the same ids as `qsa_topk_ref`.
pub(super) fn topk_matches_original(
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
    rig.select.launch(0, LinearLaunch::new(rows as u32, 256, stream), &mut a_old).expect("old topk");
    context.driver.api.synchronize().expect("sync");
    let old_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = std::time::Instant::now();
    rig.late.launch(TOPK_FAST, LinearLaunch::new(rows as u32, 256, stream), &mut a_new).expect("new topk");
    context.driver.api.synchronize().expect("sync");
    let new_ms = t1.elapsed().as_secs_f64() * 1e3;
    guard.finish().expect("finish");
    let (o, n) = (download(&ids_o, out_len), download(&ids_n, out_len));
    assert!(o == n, "case {case} (p0 {p0}, rows {rows}, style {style}): ids differ");
    eprintln!(
        "QSA-LATE topk case {case} p0={p0} rows={rows} style={style}: ids equal ({} bytes); \
         original {old_ms:.3} ms, fast {new_ms:.3} ms",
        out_len
    );
}

/// The score scan: a clean tile, then a NaN inside a row's blocks, then a NaN beyond its last block.
pub(super) fn scan_flags_match_original(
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
pub(super) fn scores_with_variant(
    scores: &[f32],
    max_blocks: usize,
    (p0, rows): (usize, usize),
    variant: usize,
) -> Vec<f32> {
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
