//! Devices of one process, opened and closed from several threads at once, as parallel tests do, the first
//! open of the process included.
//!
//! On a machine without a GPU adapter every open reports why instead, which must be as safe.

use std::io::{self, Write};
use std::process;
use std::sync::mpsc::{self, RecvTimeoutError};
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
    let opened: Vec<usize> = (0..THREADS).map(|_| next_result(&finished)).collect();
    let all = |rounds| opened.iter().all(|n| *n == rounds);
    assert!(
        all(ROUNDS) || all(0),
        "only some opens succeeded: {opened:?}"
    );
}

/// The next thread's count. On a stuck thread the process aborts: a panic would leave it running, because
/// the exit handlers of the driver wait for the same deadlock. The message goes to stderr directly, past the
/// harness's capture, which the abort would discard.
fn next_result(finished: &mpsc::Receiver<usize>) -> usize {
    match finished.recv_timeout(LIMIT) {
        Ok(opened) => opened,
        Err(RecvTimeoutError::Disconnected) => {
            panic!("a thread that opens and closes devices has failed")
        }
        Err(RecvTimeoutError::Timeout) => {
            let _ = writeln!(
                io::stderr(),
                "a thread that opens and closes devices is stuck after {LIMIT:?}"
            );
            process::abort()
        }
    }
}

/// Whether a device opened; it is closed again before returning.
fn open_and_close() -> bool {
    Gpu::new()
        .map(drop)
        .inspect_err(|e| eprintln!("skipped: {e}"))
        .is_ok()
}
