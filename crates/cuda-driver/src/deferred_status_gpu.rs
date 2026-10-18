//! Model-free GPU proof of the deferred guard status machinery (deferred_status.rs): the stream-ordered zero, the DtoH into the pinned
//! ring, the ordering events, the ring wrap and the poisoning, against the immediate evaluation. Enable with
//! `LELEKA_PREFILL_STAGE_GPU=yes` (`cargo test -p leleka-cuda-driver --features cuda-driver deferred -- --ignored`).
use super::*;
use crate::{Context, DeviceBuffer, Driver};

fn status_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn deferred_status_equals_the_immediate_evaluation_and_poisons() {
    assert_eq!(std::env::var("LELEKA_PREFILL_STAGE_GPU").ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(1usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let blas = workspace.blas().expect("blas");
    let stride = 4usize;
    let rows = 8usize;
    let bytes = rows * stride * 4;
    let order = [0usize, 1, 2, 3];
    let labels = ["n", "d", "s", "u"];
    let mut status: DeviceBuffer<'_> = context.allocate(4096).expect("alloc");
    let handle = status.handle.expect("handle");
    let put = |status: &mut DeviceBuffer<'_>, words: &[u32]| {
        let mut b = status_bytes(words);
        b.resize(4096, 0);
        status.copy_from(&b).expect("upload");
    };
    let run = |status: &mut DeviceBuffer<'_>, words: &[u32]| {
        let guard = context.enter().expect("enter");
        begin(&context, handle, bytes, blas.stream(), 4096).expect("begin");
        blas.synchronize().expect("sync");
        put(status, words); // stands in for the kernels' flag writes
        finish(&context, handle, bytes, blas.stream(), stride, &order, &labels).expect("finish");
        guard.finish().expect("pop");
    };
    // clean run, the zeroing must have cleared the previous words
    run(&mut status, &vec![0; rows * stride]);
    run(&mut status, &vec![0; rows * stride]);
    assert_eq!(pending(), 2);
    resolve(&context).expect("clean runs");
    assert_eq!(pending(), 0);
    // more runs than slots: the ring wraps and resolves its oldest entries by itself
    for _ in 0..150 {
        run(&mut status, &vec![0; rows * stride]);
    }
    assert!(pending() <= 64);
    resolve(&context).expect("wrapped ring");
    // a set flag: same label as the immediate evaluation
    let mut words = vec![0u32; rows * stride];
    words[3 * stride + 2] = 1;
    run(&mut status, &words);
    let expected = evaluate(&status_bytes(&words), stride, &order, &labels).unwrap_err();
    let got = resolve(&context).unwrap_err();
    assert_eq!(format!("{got:?}"), format!("{expected:?}"));
    assert!(context.is_poisoned());
    assert!(matches!(context.enter(), Err(Error::ContextPoisoned)));
}
