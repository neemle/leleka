//! Tests of the original host stage: the FP16 block-scale finite rule per routed format, and the helper-thread
//! protocol (wait refuses over-long reads, finish cancels waiters and leaves no helper copying from a released bank).

use super::*;
#[test]
fn scales_finite_matches_the_one_fp16_field_rule() {
    for (kind, block) in [(8u32, 34usize), (18, 98), (21, 110), (22, 82), (23, 136), (20, 18), (42, 18)] {
        let mut bytes = vec![0x11u8; block * 3];
        assert!(scales_finite(kind, &bytes));
        for bits in [0x7c00u16, 0x7e00, 0xfc00, 0x7c01, 0xffff] {
            bytes[block..block + 2].copy_from_slice(&bits.to_le_bytes());
            assert!(!scales_finite(kind, &bytes), "kind {kind} bits {bits:#x}");
        }
        bytes[block..block + 2].copy_from_slice(&0x7bffu16.to_le_bytes());
        assert!(scales_finite(kind, &bytes));
        assert!(!scales_finite(kind, &bytes[..block + 1]), "partial block");
    }
    assert!(!scales_finite(0, &[0u8; 34]), "a kind no routed expert has");
}

#[test]
fn trellis_rows_are_checked_at_the_scales_that_end_each_row() {
    let kind = staged_check_kind(200, 2);
    assert_eq!(staged_check_kind(21, 2), 21);
    let row = 2 * 98;
    let mut bytes = vec![0x11u8; row * 3];
    assert!(scales_finite(kind, &bytes));
    // code bytes may hold any pattern
    bytes[row..row + 96].fill(0xff);
    assert!(scales_finite(kind, &bytes));
    for scale in [2 * 96, row + 2 * 96 + 2, 3 * row - 2] {
        let saved = [bytes[scale], bytes[scale + 1]];
        bytes[scale..scale + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(!scales_finite(kind, &bytes), "scale at {scale}");
        bytes[scale..scale + 2].copy_from_slice(&saved);
    }
    assert!(!scales_finite(kind, &bytes[..row + 1]), "partial row");
    assert!(!scales_finite(200, &bytes), "no row length");
}

/// `ring` zeroed page-aligned heap buffers: the allocations to free later and their addresses.
fn zeroed_ring(ring: usize, buffer_bytes: usize) -> (Vec<(*mut u8, std::alloc::Layout)>, Vec<usize>) {
    let layout = std::alloc::Layout::from_size_align(buffer_bytes.next_multiple_of(4096), 4096).unwrap();
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for _ in 0..ring {
        // SAFETY: non-zero size, valid power-of-two alignment.
        let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!pointer.is_null());
        allocations.push((pointer, layout));
        buffers.push(pointer as usize);
    }
    (allocations, buffers)
}
/// The shared helper state over those buffers, no job published.
fn manual_shared(buffers: Vec<usize>, buffer_bytes: usize) -> Arc<Shared> {
    Arc::new(Shared {
        wake: Mutex::new(Wake { generation: 0, jobs: Arc::from(Vec::new()), quit: false }),
        cv: Condvar::new(),
        head: AtomicU64::new(0),
        ready: (0..MAX_JOBS).map(|_| AtomicU32::new(0)).collect(),
        released: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        buffers: buffers.into_boxed_slice(),
        buffer_bytes,
    })
}
/// A stage over zeroed heap buffers and no CUDA: the helper protocol (claims, ring reuse, `finish`) is host code.
fn manual_stage(ring: usize, buffer_bytes: usize, threads: usize) -> HostStage {
    let (allocations, buffers) = zeroed_ring(ring, buffer_bytes);
    let shared = manual_shared(buffers, buffer_bytes);
    let handles = (0..threads)
        .map(|_| {
            let shared = Arc::clone(&shared);
            thread::spawn(move || shared.work())
        })
        .collect();
    HostStage {
        shared,
        threads: handles,
        allocations,
        registered: Vec::new(),
        api: None,
        generation: 0,
        jobs: 0,
        sizes: Vec::new(),
        issued: 0,
        poisoned: false,
        job_list: None,
        verified: 0,
    }
}
/// Three Q2_0/IQ4_NL-sized (kind 20, 18-byte) blocks with a finite FP16 scale (1.0) and `fill` payload.
fn blocks(fill: u8) -> Vec<u8> {
    let mut bytes = vec![fill; 54];
    for block in bytes.as_chunks_mut::<18>().0.iter_mut() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    bytes
}
fn job(bytes: &[u8]) -> Job {
    let piece = |i: usize| (bytes[i * 18..].as_ptr() as usize, 18, 20);
    Job { pieces: [piece(0), piece(1), piece(2)], priority: 0 }
}

/// `wait` hands out `length` bytes of a page-locked buffer that production allocates uninitialised: a length
/// beyond what the job's helper copied would expose bytes nobody wrote (or a previous job's).
#[test]
fn wait_refuses_a_length_beyond_the_bytes_the_job_copied() {
    let mut stage = manual_stage(2, 108, 2);
    let (a, b) = (blocks(0x11), blocks(0x22));
    stage.start(vec![job(&a), job(&b)]).unwrap();
    assert_eq!(stage.wait(0, 54, || Ok(0)).unwrap(), &a[..]);
    stage.issued(0);
    assert!(stage.wait(1, 108, || Ok(0)).is_err(), "108 bytes of a 54-byte job");
    assert_eq!(stage.wait(1, 54, || Ok(0)).unwrap(), &b[..]);
    stage.issued(1);
    stage.finish();
    stage.close().unwrap();
}

/// `finish` is also the early-return path of a layer whose earlier DMAs may still be reading the ring. A helper
/// already holding job 2's claim but waiting for buffer 0's DMA (`released`) must be cancelled by it, not
/// released by `finish`'s own `released = MAX` store into overwriting that buffer.
#[test]
fn finish_cancels_a_helper_that_waits_for_a_buffer_still_being_read() {
    let mut stage = manual_stage(2, 54, 3);
    let (a, b, c) = (blocks(0x11), blocks(0x22), blocks(0x33));
    stage.start(vec![job(&a), job(&b), job(&c)]).unwrap();
    assert_eq!(stage.wait(0, 54, || Ok(0)).unwrap(), &a[..]);
    stage.issued(0);
    assert_eq!(stage.wait(1, 54, || Ok(0)).unwrap(), &b[..]);
    stage.issued(1);
    // all three claimed: job 2 spins on `released > 0` (job 0's DMA never completes here)
    while stage.shared.head.load(Ordering::Acquire) & 0xffff != 3 {
        thread::yield_now();
    }
    thread::sleep(std::time::Duration::from_millis(50));
    stage.finish();
    // SAFETY: `finish` returned with `active == 0`: no helper touches the buffer any more.
    let buffer = unsafe { std::slice::from_raw_parts(stage.shared.buffers[0] as *const u8, 54) };
    assert_eq!(buffer, &a[..], "job 2 must not copy into buffer 0 after finish");
    assert_eq!(stage.shared.ready[2].load(Ordering::Acquire), 0);
    stage.close().unwrap();
}

/// `finish` must not return while a helper that claimed a job BEFORE it can still read the bank (the caller releases
/// the bank right after). That is a store-buffering (Dekker) pair -- `finish`: store `head`, load `active`; helper:
/// increment `active`, claim from `head` -- which needs SeqCst on all four accesses. The window is a few nanoseconds,
/// so this is a statistical guard: the bank is poisoned (scale bytes 0xff) right after `finish`, and a straggler's late
/// copy would show up as 0xff bytes in a ring buffer. HONEST LIMIT: with the four orderings reverted to
/// AcqRel/Release/Acquire it did not fail in 80 runs x 4000 rounds on an i9-11900H, whereas deleting the `active` wait
/// in `finish` failed 2 of 40 runs: it guards gross regressions, not the store-buffering window itself; that rests on
/// the memory-model argument.
#[test]
fn finish_leaves_no_helper_copying_from_a_released_bank() {
    const JOBS: usize = 8; // == ring: every claimed job copies at once (no waiting for a DMA)
    let mut stage = manual_stage(JOBS, 54, 6);
    for round in 0..4000usize {
        let mut bank: Vec<Vec<u8>> = (0..JOBS).map(|_| blocks(0x11)).collect();
        let jobs: Vec<Job> = bank.iter().map(|bytes| job(bytes)).collect();
        stage.start(jobs).unwrap();
        // sweep `finish` across the helpers' wake-up and claim window (0..~40 us)
        for _ in 0..(round * 7919) % 1000 {
            std::hint::spin_loop();
        }
        stage.finish();
        for bytes in &mut bank {
            bytes.fill(0xff);
        }
        // give a (buggy) straggler time to complete the copy it started
        for _ in 0..50 {
            std::hint::spin_loop();
        }
        for &buffer in stage.shared.buffers.iter() {
            // SAFETY: `finish` returned with `active == 0`, so no helper may touch the ring buffers any more.
            let bytes = unsafe { std::slice::from_raw_parts(buffer as *const u8, 54) };
            assert!(!bytes.contains(&0xff), "round {round}: a helper copied from the bank after finish returned");
        }
    }
    stage.close().unwrap();
}
