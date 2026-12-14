//! Devices of one process, opened and closed from several threads at once, as parallel tests do, the first
//! open of the process included.
//!
//! On a machine without a GPU adapter every open reports why instead, which must be as safe.

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use leleka_igpu::Gpu;

const THREADS: usize = 4;
const ROUNDS: usize = 8;
/// One open and close takes well under a second; a teardown that deadlocks in a driver never returns.
const LIMIT: Duration = Duration::from_secs(120);

#[test]
fn devices_open_and_close_from_several_threads_at_once() {
    let (done, finished) = mpsc::channel();
    for _ in 0..THREADS {
        let done = done.clone();
        thread::spawn(move || {
            let opened = (0..ROUNDS).filter(|_| open_and_close()).count();
            done.send(opened).expect("the test waits for every thread");
        });
    }
    drop(done);
    let opened: Vec<usize> = (0..THREADS)
        .map(|_| finished.recv_timeout(LIMIT).expect("a thread that opens and closes devices is stuck or has failed"))
        .collect();
    let all = |rounds| opened.iter().all(|n| *n == rounds);
    assert!(all(ROUNDS) || all(0), "only some opens succeeded: {opened:?}");
}

/// Whether a device opened; it is closed again before returning.
fn open_and_close() -> bool {
    Gpu::new().map(drop).inspect_err(|e| eprintln!("skipped: {e}")).is_ok()
}
