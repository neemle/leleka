//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use std::sync::atomic::AtomicBool;

use super::*;
use crate::device::release_unless_lost;

#[test]
fn q8_0_repacking_separates_quants_and_half_scales() {
    let mut blocks = Vec::new();
    for b in 0..3u8 {
        blocks.extend_from_slice(&(0x3C00u16 + u16::from(b)).to_le_bytes());
        blocks.extend((0..32u8).map(|i| i.wrapping_mul(7).wrapping_add(b)));
    }
    let (quants, scales) = repack_q8_0(&blocks);
    assert_eq!(quants.len(), 24);
    assert_eq!(quants[0], u32::from_le_bytes([0, 7, 14, 21]));
    assert_eq!(quants[8], u32::from_le_bytes([1, 8, 15, 22]));
    assert_eq!(scales, vec![0x3C00 | (0x3C01 << 16), 0x3C02]);
}

#[test]
fn mxfp4_repacking_separates_nibbles_and_exponents() {
    let mut blocks = Vec::new();
    for b in 0..5u8 {
        blocks.push(120 + b);
        blocks.extend((0..16u8).map(|i| i + 16 * b));
    }
    let (nibbles, exponents) = repack_mxfp4(&blocks);
    assert_eq!(nibbles.len(), 20);
    assert_eq!(nibbles[0], u32::from_le_bytes([0, 1, 2, 3]));
    assert_eq!(nibbles[4], u32::from_le_bytes([16, 17, 18, 19]));
    assert_eq!(exponents, vec![u32::from_le_bytes([120, 121, 122, 123]), 124]);
}

#[test]
fn activations_get_float_scales() {
    let mut blocks = Vec::new();
    blocks.extend_from_slice(&0x4000u16.to_le_bytes()); // 2.0
    blocks.extend(0..32u8);
    let (quants, scales) = repack_activations(&blocks);
    assert_eq!(scales, vec![2.0]);
    assert_eq!(quants.len(), 8);
}

fn xorshift_bytes(seed: u64) -> impl FnMut() -> u8 {
    let mut seed = seed;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u8
    }
}

/// The straightforward Q8_0 definition: the quants as words, the half scales packed in pairs.
fn plain_q8_0(q8: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let mut want_q = Vec::new();
    let mut halves = Vec::new();
    for b in q8.as_chunks::<Q8_0_BYTES>().0 {
        halves.push(u16::from_le_bytes([b[0], b[1]]));
        want_q.extend(le_words(&b[2..]));
    }
    let want_s: Vec<u32> = halves
        .chunks(2)
        .map(|p| u32::from(p[0]) | (u32::from(*p.get(1).unwrap_or(&0)) << 16))
        .collect();
    (want_q, want_s)
}

/// The straightforward MXFP4 definition: the nibbles as words, the exponents packed as words.
fn plain_mxfp4(mx: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let mut want_n = Vec::new();
    let mut want_e = Vec::new();
    for b in mx.as_chunks::<MXFP4_BYTES>().0 {
        want_e.push(b[0]);
        want_n.extend(le_words(&b[1..]));
    }
    (want_n, le_words(&want_e))
}

/// The straightforward definitions, to check the threaded repackers against on inputs large enough to be
/// split (ragged sizes included).
#[test]
fn threaded_repacking_equals_the_plain_definition() {
    let mut next = xorshift_bytes(0x1234_5678_9ABC_DEF1u64);
    for n in [20_000usize, 40_001, 65_536 + 3] {
        let q8: Vec<u8> = (0..n * Q8_0_BYTES).map(|_| next()).collect();
        let (quants, scales) = repack_q8_0(&q8);
        let (want_q, want_s) = plain_q8_0(&q8);
        assert!(quants == want_q && scales == want_s, "q8_0, {n} blocks");

        let mx: Vec<u8> = (0..n * MXFP4_BYTES).map(|_| next()).collect();
        let (nibbles, exponents) = repack_mxfp4(&mx);
        let (want_n, want_e) = plain_mxfp4(&mx);
        assert!(nibbles == want_n && exponents == want_e, "mxfp4, {n} blocks");
    }
}

#[test]
fn empty_inputs_repack_to_nothing() {
    assert!(repack_q8_0(&[]).0.is_empty());
    assert!(repack_mxfp4(&[0u8; 16]).0.is_empty());
}

/// The buffer memory of the process device, in bytes.
fn buffer_bytes(gpu: &Gpu) -> isize {
    gpu.device.get_internal_counters().hal.buffer_memory.read()
}

/// The arguments of a test process that runs the test `name` and no other.
fn own_process_args(name: &str) -> [&str; 3] {
    [name, "--exact", "--nocapture"]
}

/// Whether this process was started to run the test `name` and no other.
fn in_own_process(name: &str) -> bool {
    std::env::args().skip(1).eq(own_process_args(name))
}

/// Runs the test `name` of this binary in a process of its own and fails when it does not pass there.
fn run_in_own_process(name: &str) {
    let this = std::env::current_exe().expect("the test binary has a path");
    let child = std::process::Command::new(this)
        .args(own_process_args(name))
        .output()
        .expect("the test binary starts");
    let report = String::from_utf8_lossy(&child.stdout);
    let messages = String::from_utf8_lossy(&child.stderr);
    eprint!("{messages}");
    assert!(
        child.status.success() && report.contains("1 passed"),
        "{name} in its own process: {}\n{report}{messages}",
        child.status
    );
}

/// Destroying the device stands in for a loss. It runs in a process of its own, because every other test of
/// this binary shares the device.
#[test]
fn a_lost_device_is_reported_and_left_alone() {
    const NAME: &str = "tests::a_lost_device_is_reported_and_left_alone";
    if !in_own_process(NAME) {
        return run_in_own_process(NAME);
    }
    let gpu = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let written = gpu.buf_u32(&[0; 1024]);
    gpu.device.destroy();
    let reopened = Gpu::new().map(drop);
    assert!(
        matches!(reopened, Err(GpuError::Unavailable(_))),
        "{reopened:?}"
    );
    drop(gpu);
    drop(written);
}

/// The flush and wait of a dropped `Gpu` runs on a device not marked lost, and on no other.
#[test]
fn a_drop_leaves_a_device_marked_lost_alone() {
    for lost in [false, true] {
        let mut released = false;
        release_unless_lost(&AtomicBool::new(lost), || released = true);
        assert_eq!(released, !lost, "marked lost: {lost}");
    }
}

/// A device failure met while a `Gpu` is dropped is a panic of wgpu. It must stay inside, also while the
/// caller is already unwinding, where an escaping one would abort the process.
#[test]
fn a_panic_of_the_device_never_unwinds_out_of_a_drop() {
    struct Releasing;
    impl Drop for Releasing {
        fn drop(&mut self) {
            release_unless_lost(&AtomicBool::new(false), || panic!("the device failed"));
        }
    }
    drop(Releasing);
    let unwound = std::panic::catch_unwind(|| {
        let _releasing = Releasing;
        panic!("the caller failed");
    });
    assert!(unwound.is_err());
}

/// The process device outlives every `Gpu`, so dropping one must free what was written but never submitted.
/// Counted on Vulkan and DX12, the backends this crate runs on; the others do not count buffer memory.
#[test]
fn dropping_a_gpu_frees_an_upload_that_was_never_submitted() {
    const WORDS: usize = 16 << 20;
    let upload = (WORDS * 4) as isize;
    let observer = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let backend = observer.info.backend;
    if !matches!(backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12) {
        return eprintln!("skipped: no buffer memory counter on {backend:?}");
    }
    let before = buffer_bytes(&observer);
    let gpu = Gpu::new().expect("the process device is open");
    let written = gpu.buf_u32(&vec![0; WORDS]);
    let seen = buffer_bytes(&gpu) - before;
    assert!(seen >= upload, "the counter does not see the upload");
    drop(written);
    drop(gpu);
    let kept = buffer_bytes(&observer) - before;
    assert!(kept < upload / 2, "{kept} bytes are still allocated");
}
