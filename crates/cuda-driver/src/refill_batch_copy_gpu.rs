//! Model-free GPU check of the batched lent-slot refill (`LELEKA_REFILL_BATCH`): `N` slots are filled from one
//! registered host buffer twice, once one `cuMemcpyHtoDAsync_v2` per piece (the per-copy refill) and once through
//! `issue_copies` (`cuMemcpyBatchAsync_v2` in calls of 512), with three pieces per slot taken role-major from three
//! regions of the buffer (gate, up, down) like `MappedExpertBank::copy_pieces` does. Every slot byte must be equal in
//! both destinations and equal to the host bytes, and the bytes between the pieces must keep their fill pattern.
//!
//! Run (one process; a fault poisons the context):
//!   cargo test --release -p leleka-cuda-driver --features cuda-driver,sm120 --lib -- --ignored --nocapture \
//!     refill_batch_copy_gpu
use crate::api::{AsyncApi, Stream};
use crate::refill_batch_copy::{HostCopy, issue_copies, per_copy};
use crate::{Context, DeviceBuffer, Driver};

const SLOTS: usize = 1024;
const SLOT: usize = 64 << 10;
const PIECE_MAX: usize = 20 << 10;
const REGION: usize = SLOTS * PIECE_MAX;
const UNTOUCHED: u8 = 0xA5;

/// The three role pieces of a slot: (source offset in the host buffer, destination offset in the slot, bytes).
fn pieces(slot: usize) -> [(usize, usize, usize); 3] {
    let len = |role: usize| 16 * (1 + (slot * 7 + role * 13) % (PIECE_MAX / 16 - 1));
    let (g, u, d) = (len(0), len(1), len(2));
    [(slot * PIECE_MAX, 0, g), (REGION + slot * PIECE_MAX, g, u), (2 * REGION + slot * PIECE_MAX, g + u, d)]
}

fn host_bytes() -> Vec<u8> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    (0..3 * REGION)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn slot_copies<'a>(host: &'a [u8], destination: u64) -> Vec<HostCopy<'a>> {
    (0..SLOTS)
        .flat_map(|slot| pieces(slot).map(move |p| (slot, p)))
        .map(|(slot, (from, at, n))| HostCopy {
            destination: destination + (slot * SLOT + at) as u64,
            source: &host[from..from + n],
        })
        .collect()
}

fn expected(host: &[u8]) -> Vec<u8> {
    let mut out = vec![UNTOUCHED; SLOTS * SLOT];
    for slot in 0..SLOTS {
        for (from, at, n) in pieces(slot) {
            out[slot * SLOT + at..slot * SLOT + at + n].copy_from_slice(&host[from..from + n]);
        }
    }
    out
}

/// Fill `dest` from `host` on `stream`, batched or per copy, and read it back.
fn fill(api: &AsyncApi, (host, dest): (&[u8], &mut DeviceBuffer<'_>), stream: Stream, batched: bool) -> Vec<u8> {
    dest.copy_from(&vec![UNTOUCHED; SLOTS * SLOT]).unwrap();
    let copies = slot_copies(host, dest.handle.expect("live buffer").qwen_address());
    eprintln!("fill batched={batched}: {} copies issued next", copies.len());
    if batched {
        let (report, refused) = issue_copies(api, &copies, stream, 512).unwrap();
        assert!(refused.is_none(), "the driver refused the batch: {refused:?}");
        assert_eq!((report.batch_calls, report.per_copy), ((3 * SLOTS).div_ceil(512), 0));
    } else {
        per_copy(api, &copies, stream).unwrap();
    }
    eprintln!("fill batched={batched}: issued, synchronising");
    api.synchronize_stream(stream).unwrap_or_else(|e| panic!("batched={batched}: synchronise failed: {e:?}"));
    dest.copy_to_owned(SLOTS * SLOT).unwrap()
}

fn compare(ctx: &Context<'_>, api: &AsyncApi, host: &[u8]) {
    let (mut one, mut batch) = (ctx.allocate(SLOTS * SLOT).unwrap(), ctx.allocate(SLOTS * SLOT).unwrap());
    let guard = ctx.enter().unwrap();
    let stream = api.create_stream().unwrap();
    guard.finish().unwrap();
    let per_copy_bytes = fill(api, (host, &mut one), stream, false);
    let batched_bytes = fill(api, (host, &mut batch), stream, true);
    let want = expected(host);
    let first_difference = (0..want.len()).find(|&i| batched_bytes[i] != per_copy_bytes[i]);
    assert_eq!(
        first_difference,
        None,
        "batched and per-copy slots differ (slot {:?})",
        first_difference.map(|i| i / SLOT)
    );
    assert!(per_copy_bytes == want, "the per-copy slots are not the host bytes");
    let guard = ctx.enter().unwrap();
    api.destroy_stream(stream).unwrap();
    guard.finish().unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn refill_batch_copy_gpu_slots_equal_per_copy() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    let mut host = host_bytes();
    let api = AsyncApi::load().unwrap();
    assert!(api.can_batch(), "the driver does not export cuMemcpyBatchAsync_v2");
    let guard = ctx.enter().unwrap();
    api.register(&mut host).unwrap();
    guard.finish().unwrap();
    compare(&ctx, &api, &host);
    let guard = ctx.enter().unwrap();
    api.unregister(&mut host).unwrap();
    guard.finish().unwrap();
    println!("refill batch copy: {SLOTS} slots x 3 pieces, batched == per copy == host bytes");
    drop(api);
    ctx.close().unwrap();
}
