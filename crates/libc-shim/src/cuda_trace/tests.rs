//! Tests of the CUDA Driver trace: untouched symbols and foreign handles pass through, a batched copy is described
//! by its count and stream, and the ring names a kernel.

use super::*;

#[test]
fn untouched_symbols_and_foreign_handles_pass_through() {
    let marker = 0x1234usize as *mut c_void;
    assert_eq!(
        interpose(std::ptr::null_mut(), c"cuLaunchKernel", marker),
        marker
    );
    assert_eq!(interpose(marker, c"cuLaunchKernel", marker), marker);
    assert_eq!(interpose(nvcuda(), c"cuInit", marker), marker);
}

#[test]
fn a_batched_copy_is_described_by_its_count_and_stream() {
    let s = State {
        ring: vec![None; 4],
        next: 1,
        names: HashMap::new(),
        stream_ok: HashMap::new(),
        ctx_ok: 0,
        capturing: HashMap::new(),
        failures: 0,
        streams: Vec::new(),
    };
    let e = Entry {
        seq: 9,
        a: 0x1000,
        b: 0x2000,
        n: 21,
        stream: 0x30,
        ..blank("batch-async")
    };
    assert_eq!(
        describe(&s, &e),
        "#9 batch-async copies 21 dsts 0x1000 srcs 0x2000 stream 0x30"
    );
}

#[test]
fn the_ring_describes_a_kernel_by_name() {
    let mut s = State {
        ring: vec![None; 4],
        next: 1,
        names: HashMap::new(),
        stream_ok: HashMap::new(),
        ctx_ok: 0,
        capturing: HashMap::new(),
        failures: 0,
        streams: Vec::new(),
    };
    s.names.insert(7, "k_moe".into());
    let e = Entry {
        seq: 3,
        a: 7,
        grid: [2, 1, 1],
        block: [128, 1, 1],
        smem: 4096,
        stream: 0x10,
        ..blank("kernel")
    };
    assert_eq!(
        describe(&s, &e),
        "#3 kernel k_moe grid 2x1x1 block 128x1x1 smem 4096 stream 0x10"
    );
}
