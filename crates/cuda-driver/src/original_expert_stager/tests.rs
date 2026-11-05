//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

/// `stop` is the fence after which the caller releases the sources the workers copy from. A worker that claimed
/// before it must have left (`active == 0`) when it returns; a claim that completes AFTER it returned would copy
/// from released memory. The window is a few nanoseconds (store-buffering on `head`/`active`), so this is a
/// statistical guard: helpers run the real claim prologue and, once `stop` returned, a flag marks the source released.
#[test]
fn stop_leaves_no_worker_claiming_after_it_returns() {
    let shared = Arc::new(Shared {
        work: Mutex::new(Work { generation: 0, quit: false, jobs: Vec::new() }),
        cv: Condvar::new(),
        head: AtomicU64::new(0),
        issued: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        ready: Vec::new(),
        started: AtomicUsize::new(0),
        failed: AtomicBool::new(false),
        error: Mutex::new(None),
        slots: Vec::new(),
    });
    let released = Arc::new(AtomicBool::new(false));
    let late = Arc::new(AtomicUsize::new(0));
    let quit = Arc::new(AtomicBool::new(false));
    let round = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let helpers: Vec<_> = (0..6)
        .map(|_| {
            let (shared, released, late, quit, round) =
                (shared.clone(), released.clone(), late.clone(), quit.clone(), round.clone());
            thread::spawn(move || {
                while !quit.load(Ordering::Acquire) {
                    let generation = round.load(Ordering::Acquire);
                    if let Some((active, _job)) = shared.enter_claim(generation) {
                        // the "copy from the source", then a check that the source was not released meanwhile
                        for _ in 0..200 {
                            std::hint::spin_loop();
                        }
                        if released.load(Ordering::SeqCst) {
                            late.fetch_add(1, Ordering::SeqCst);
                        }
                        drop(active);
                    } else {
                        std::hint::spin_loop();
                    }
                }
            })
        })
        .collect();
    for generation in 1..=100_000u32 {
        round.store(generation, Ordering::Release);
        shared.head.store((u64::from(generation) << 32) | (4000 << 16), Ordering::Release);
        for _ in 0..20 {
            std::hint::spin_loop();
        }
        shared.stop(generation);
        released.store(true, Ordering::SeqCst);
        for _ in 0..400 {
            std::hint::spin_loop();
        }
        released.store(false, Ordering::SeqCst);
    }
    quit.store(true, Ordering::Release);
    for helper in helpers {
        helper.join().unwrap();
    }
    assert_eq!(late.load(Ordering::SeqCst), 0, "a worker claimed after stop returned");
}
