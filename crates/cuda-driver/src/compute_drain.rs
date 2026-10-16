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
static DRAINS: AtomicUsize = AtomicUsize::new(0);
/// Scoped drains since the last call (reported once per chunk stream).
pub(crate) fn take_drains() -> usize {
    DRAINS.swap(0, Ordering::Relaxed)
}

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
    DRAINS.fetch_add(1, Ordering::Relaxed);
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
