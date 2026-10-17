//! Stream-scoped drains for the prompt chunk's expert stream (prefill.cpp `stream_all`).
//!
//! Every compute producer of the prefill path drains with `cuCtxSynchronize`, which also waits for the expert
//! copies queued on the chunk's copy stream: no copy could ever overlap a mixer. While a chunk's copy stream is
//! the registered *background* stream, `Api::synchronize` instead waits for the legacy default stream and every
//! registered compute stream except the background one. Every stream the crate creates is registered here
//! (blas, Original schedule, owned-copy, swap), so the only work a drain no longer waits for is the chunk's copy
//! stream, whose consumers order themselves with the per-slot `copied`/`used` events. Outside a chunk stream
//! (background == 0) a drain is the unchanged context-wide `cuCtxSynchronize`.
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static STREAMS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static BACKGROUND: AtomicUsize = AtomicUsize::new(0);


pub(crate) fn register(stream: usize) {
    if stream == 0 {
        return;
    }
    let mut all = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    if !all.contains(&stream) {
        all.push(stream);
    }
}
pub(crate) fn unregister(stream: usize) {
    let mut all = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|s| *s != stream);
    let _ = BACKGROUND.compare_exchange(stream, 0, Ordering::SeqCst, Ordering::SeqCst);
}
/// The chunk's copy stream (0 clears): drains stop waiting for it.
pub(crate) fn set_background(stream: usize) {
    BACKGROUND.store(stream, Ordering::SeqCst);
}
pub(crate) fn background() -> usize {
    BACKGROUND.load(Ordering::SeqCst)
}
/// Drain the legacy default stream and every registered stream but the background one.
pub(crate) fn drain(mut sync: impl FnMut(usize) -> crate::Result<()>) -> crate::Result<()> {
    let background = background();
    let mut result = sync(0);
    let all = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    for &stream in all.iter() {
        if stream != background {
            let r = sync(stream);
            if result.is_ok() {
                result = r;
            }
        }
    }
    result
}
/// LELEKA_PREFILL_ALLOC_TRACE=1: while a chunk stream is in flight, every device allocation / free (cuMemFree and
/// cuMemAlloc synchronize the whole device, copy stream included) prints once per call site (first 64 events).
pub(crate) fn note_alloc(what: &str, bytes: usize) {
    if background() == 0 {
        return;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    if !*ON.get_or_init(|| std::env::var_os("LELEKA_PREFILL_ALLOC_TRACE").is_some_and(|v| v == "1")) {
        return;
    }
    if SEEN.fetch_add(1, Ordering::Relaxed) < 64 {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let frames: Vec<&str> = trace
            .lines()
            .filter(|l| l.contains("leleka_cuda_driver::") || l.contains("leleka_runtime::"))
            .take(5)
            .collect();
        eprintln!("PREFILL-ALLOC {what} bytes={bytes} at {}", frames.join(" <- "));
    }
}

const KINDS: usize = 8;
static SHOWN: AtomicUsize = AtomicUsize::new(0);
static BLOCK_NS: [AtomicUsize; KINDS] = [const { AtomicUsize::new(0) }; KINDS];
static BLOCK_N: [AtomicUsize; KINDS] = [const { AtomicUsize::new(0) }; KINDS];
/// Run a host-blocking driver call (0 alloc, 1 free, 2 H2D, 3 D2H, 4 memset, 5 scoped drain, 6 D2D, 7 other stream/event sync), timing it while a chunk
/// stream is in flight.
pub(crate) fn timed<T>(kind: usize, f: impl FnOnce() -> T) -> T {
    if background() == 0 {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    let took = started.elapsed();
    BLOCK_NS[kind].fetch_add(took.as_nanos() as usize, Ordering::Relaxed);
    BLOCK_N[kind].fetch_add(1, Ordering::Relaxed);
    // LELEKA_PREFILL_STALL_TRACE=1: every blocking call over 2 ms (first 80) with its callers
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if took.as_micros() > 2000
        && *ON.get_or_init(|| std::env::var_os("LELEKA_PREFILL_STALL_TRACE").is_some_and(|v| v == "1"))
        && SHOWN.fetch_add(1, Ordering::Relaxed) < 40
    {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let frames: Vec<&str> = trace
            .lines()
            .filter(|l| l.contains("leleka_cuda_driver::") || l.contains("leleka_runtime::"))
            .skip(1)
            .take(6)
            .collect();
        eprintln!("PREFILL-STALL kind={kind} ms={:.1} at {}", took.as_secs_f64() * 1e3, frames.join(" <- "));
    }
    out
}
/// `alloc n/ms free n/ms h2d n/ms d2h n/ms memset n/ms drain n/ms` since the last call.
pub(crate) fn take_blocking_report() -> String {
    SHOWN.store(0, Ordering::Relaxed);
    let names = ["alloc", "free", "h2d", "d2h", "memset", "drain", "d2d", "streamsync"];
    (0..KINDS)
        .map(|k| {
            let n = BLOCK_N[k].swap(0, Ordering::Relaxed);
            let ms = BLOCK_NS[k].swap(0, Ordering::Relaxed) as f64 / 1e6;
            format!("{}={}/{:.1}ms", names[k], n, ms)
        })
        .collect::<Vec<_>>()
        .join(" ")
}
