//! Tests that pin the expert stager's stop fence: after stop returns, no worker may still be claiming a job that
//! would copy from a released source (helpers run the real claim prologue against a shared state and flag late claims).

use super::*;

/// The flags the claim helpers and the stop loop share.
#[derive(Clone)]
struct StopProbe {
    released: Arc<AtomicBool>,
    late: Arc<AtomicUsize>,
    quit: Arc<AtomicBool>,
    round: Arc<std::sync::atomic::AtomicU32>,
}

fn idle_shared() -> Arc<Shared> {
    Arc::new(Shared {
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
    })
}

/// One helper: run the real claim prologue until told to quit, and count a claim that outlived the released source.
fn claim_until_quit(shared: &Shared, probe: &StopProbe) {
    while !probe.quit.load(Ordering::Acquire) {
        let generation = probe.round.load(Ordering::Acquire);
        if let Some((active, _job)) = shared.enter_claim(generation) {
            // the "copy from the source", then a check that the source was not released meanwhile
            for _ in 0..200 {
                std::hint::spin_loop();
            }
            if probe.released.load(Ordering::SeqCst) {
                probe.late.fetch_add(1, Ordering::SeqCst);
            }
            drop(active);
        } else {
            std::hint::spin_loop();
        }
    }
}

fn spawn_claim_helpers(shared: &Arc<Shared>, probe: &StopProbe) -> Vec<thread::JoinHandle<()>> {
    (0..6)
        .map(|_| {
            let (shared, probe) = (shared.clone(), probe.clone());
            thread::spawn(move || claim_until_quit(&shared, &probe))
        })
        .collect()
}

fn stop_in_rounds(shared: &Shared, probe: &StopProbe) {
    for generation in 1..=100_000u32 {
        probe.round.store(generation, Ordering::Release);
        shared.head.store((u64::from(generation) << 32) | (4000 << 16), Ordering::Release);
        for _ in 0..20 {
            std::hint::spin_loop();
        }
        shared.stop(generation);
        probe.released.store(true, Ordering::SeqCst);
        for _ in 0..400 {
            std::hint::spin_loop();
        }
        probe.released.store(false, Ordering::SeqCst);
    }
}

/// `stop` is the fence after which the caller releases the sources the workers copy from. A worker that claimed
/// before it must have left (`active == 0`) when it returns; a claim that completes AFTER it returned would copy
/// from released memory. The window is a few nanoseconds (store-buffering on `head`/`active`), so this is a
/// statistical guard: helpers run the real claim prologue and, once `stop` returned, a flag marks the source released.
#[test]
fn stop_leaves_no_worker_claiming_after_it_returns() {
    let shared = idle_shared();
    let probe = StopProbe {
        released: Arc::new(AtomicBool::new(false)),
        late: Arc::new(AtomicUsize::new(0)),
        quit: Arc::new(AtomicBool::new(false)),
        round: Arc::new(std::sync::atomic::AtomicU32::new(0)),
    };
    let helpers = spawn_claim_helpers(&shared, &probe);
    stop_in_rounds(&shared, &probe);
    probe.quit.store(true, Ordering::Release);
    for helper in helpers {
        helper.join().unwrap();
    }
    assert_eq!(probe.late.load(Ordering::SeqCst), 0, "a worker claimed after stop returned");
}
