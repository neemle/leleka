//! GPU timing helper of the QSA late tests: launches the decode scores kernel and the reference top-k at one
//! (position, query count) shape and reports warm microseconds per launch.

use super::{
    A, CAP, Context, DeviceBuffer, KernelArguments, KernelModule, Rng, decode_inputs, handle, topk_args, upload,
};
use crate::ple_batch_ffi::LinearLaunch;

/// Times the decode scores kernel and the top-k at one `(pos, nq)` shape, 20 warm launches each.
pub(super) fn time_scores_and_topk(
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
    let scores_us =
        time_warm(context, &mut || select.launch(0, LinearLaunch::new(256, 256, stream), &mut sa).expect("scores"));
    let mut ta = topk_args(max_blocks, (&scores_d, &steps_d), &ids_d);
    let topk_us =
        time_warm(context, &mut || select.launch(1, LinearLaunch::new(nq as u32, 256, stream), &mut ta).expect("topk"));
    guard.finish().expect("finish");
    eprintln!(
        "QSA-DECODE-SCORES pos={pos} nq={nq} n_bid={n_bid_max}: qsa_decode_scores {scores_us:.1} us, \
         qsa_topk_ref {topk_us:.1} us (per layer, warm)"
    );
}

/// One warm-up run, then 20 timed runs drained once; microseconds per run.
pub(super) fn time_warm(context: &Context<'_>, run: &mut dyn FnMut()) -> f64 {
    run();
    context.driver.api.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        run();
    }
    context.driver.api.synchronize().expect("sync");
    t0.elapsed().as_secs_f64() * 1e6 / 20.0
}
