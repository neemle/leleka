//! Stream-scoped drains for the prompt chunk's expert stream (prefill.cpp `stream_all`).
//!
//! Every compute producer of the prefill path drains with `cuCtxSynchronize`, which also waits for the expert
//! copies queued on the chunk's copy stream: no copy could ever overlap a mixer. While a chunk's copy stream is
//! the registered *background* stream, `Api::synchronize` instead waits for the legacy default stream and every
//! registered compute stream except the background one. Every stream the crate creates is registered here
//! (blas, Original schedule, owned-copy, swap), so the only work a drain no longer waits for is the chunk's copy
//! stream, whose consumers order themselves with the per-slot `copied`/`used` events. Outside a chunk stream
//! (background == 0) a drain is the unchanged context-wide `cuCtxSynchronize`.
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static STREAMS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static BACKGROUND: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LOCAL_DRAINS: Cell<u32> = const { Cell::new(0) };
}

/// While alive, every context drain of this thread (the one `DeviceBuffer` copies and fixed kernels end with) waits for
/// the legacy default stream only (`cuStreamSynchronize(0)`) instead of the whole context. For host work that uses
/// only its own buffers on the default stream (the decode-time PLE row gather) and runs while a draft or swap stream
/// is busy: a context-wide drain would wait for that stream too and turn the overlap into a serial wait. All streams
/// of this crate are NON_BLOCKING, so the default stream does not order itself against them.
pub struct LocalDrain(());

impl LocalDrain {
    pub fn enter() -> Self {
        LOCAL_DRAINS.with(|n| n.set(n.get() + 1));
        Self(())
    }
}

impl Drop for LocalDrain {
    fn drop(&mut self) {
        LOCAL_DRAINS.with(|n| n.set(n.get().saturating_sub(1)));
    }
}

/// A `LocalDrain` is alive on this thread.
pub(crate) fn local_drain() -> bool {
    LOCAL_DRAINS.with(|n| n.get() > 0)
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
/// Every registered stream except `except` and the chunk's background copy stream, plus the legacy default stream
/// (0): the streams whose later work must be ordered after a stream's deferred-guard run (deferred_status.rs).
pub(crate) fn streams_except(except: usize) -> Vec<usize> {
    let all = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let background = background();
    std::iter::once(0usize).chain(all.iter().copied().filter(|&s| s != except && s != background)).collect()
}
/// Drain the legacy default stream and every registered stream but the background one.
pub(crate) fn drain(sync: impl FnMut(usize) -> crate::Result<()>) -> crate::Result<()> {
    let all = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    drain_set(&all, background(), sync)
}
/// The legacy default stream first, then each stream of `all` except `background`; the first error wins but every
/// stream is still waited for.
fn drain_set(all: &[usize], background: usize, mut sync: impl FnMut(usize) -> crate::Result<()>) -> crate::Result<()> {
    let mut result = sync(0);
    for &stream in all {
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
    if !*ON.get_or_init(|| crate::settings::var_os("LELEKA_PREFILL_ALLOC_TRACE").is_some_and(|v| v == "1")) {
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
static SITES: Mutex<std::collections::BTreeMap<String, (usize, usize)>> = Mutex::new(std::collections::BTreeMap::new());
static BLOCK_NS: [AtomicUsize; KINDS] = [const { AtomicUsize::new(0) }; KINDS];
static BLOCK_N: [AtomicUsize; KINDS] = [const { AtomicUsize::new(0) }; KINDS];
/// Run a host-blocking driver call (0 alloc, 1 free, 2 H2D, 3 D2H, 4 memset, 5 scoped drain, 6 D2D, 7 other
/// stream/event sync), timing it while a chunk stream is in flight.
pub(crate) fn timed<T>(kind: usize, f: impl FnOnce() -> T) -> T {
    if background() == 0 {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    let took = started.elapsed();
    BLOCK_NS[kind].fetch_add(took.as_nanos() as usize, Ordering::Relaxed);
    BLOCK_N[kind].fetch_add(1, Ordering::Relaxed);
    if stall_trace() {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        note_site(kind, took, &trace);
    }
    if took.as_micros() > 2000 && stall_trace() && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        eprintln!("PREFILL-STALL kind={kind} ms={:.1} at {}", took.as_secs_f64() * 1e3, stall_frames(&trace));
    }
    out
}
/// LELEKA_PREFILL_STALL_TRACE=1: every blocking call over 2 ms (first 40 per chunk) with its callers, and a
/// per-call-site histogram of the host-to-device / device-to-host / memset / device-to-device calls
fn stall_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::settings::var_os("LELEKA_PREFILL_STALL_TRACE").is_some_and(|v| v == "1"))
}
/// The driver and runtime frames of a backtrace taken in `timed`, past `timed` itself.
fn stall_frames(trace: &str) -> String {
    let frames: Vec<&str> = trace
        .lines()
        .filter(|l| l.contains("leleka_cuda_driver::") || l.contains("leleka_runtime::"))
        .skip(1)
        .take(6)
        .collect();
    frames.join(" <- ")
}
/// Adds one blocking call of `took` to the histogram of its call site.
fn note_site(kind: usize, took: std::time::Duration, trace: &str) {
    let key = format!("kind={kind} {}", stall_frames(trace));
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let entry = sites.entry(key).or_insert((0, 0));
    entry.0 += 1;
    entry.1 += took.as_nanos() as usize;
}
/// `alloc n/ms free n/ms h2d n/ms d2h n/ms memset n/ms drain n/ms` since the last call.
pub(crate) fn take_blocking_report() -> String {
    SHOWN.store(0, Ordering::Relaxed);
    let sites = std::mem::take(&mut *SITES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut ranked: Vec<_> = sites.into_iter().collect();
    ranked.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
    for (site, (n, ns)) in ranked.iter().take(48) {
        eprintln!("PREFILL-SITE n={n} ms={:.1} {site}", *ns as f64 / 1e6);
    }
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

static ZERO_MEMSET: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Harness switch (`LELEKA_PREFILL_STREAM_SEQ` bit 1): -1 = default (on; `LELEKA_PREFILL_ZERO_MEMSET=0` disables).
pub fn set_zero_memset(on: bool) {
    ZERO_MEMSET.store(i8::from(on), Ordering::Relaxed);
}
/// Whether all-zero host-to-device uploads become device memsets while a chunk stream is in flight (the upload is a
/// copy-engine transfer that waits behind the expert copies; the memset is not).
pub(crate) fn zero_memset() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    background() != 0
        && match ZERO_MEMSET.load(Ordering::Relaxed) {
            0 => false,
            1 => true,
            _ => *ENV.get_or_init(|| crate::settings::var_os("LELEKA_PREFILL_ZERO_MEMSET").is_none_or(|v| v != "0")),
        }
}

static DEPTH_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
/// Harness switch (`LELEKA_PREFILL_STREAM_SEQ` `value:depth`): issuer-thread depth for the next chunks (0 = env).
pub fn set_issue_depth(depth: usize) {
    DEPTH_OVERRIDE.store(depth, Ordering::Relaxed);
}
pub(crate) fn issue_depth_override() -> usize {
    DEPTH_OVERRIDE.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drain_waits_for_default_and_compute_streams_but_not_the_background_one() {
        let mut seen = Vec::new();
        drain_set(&[11, 12, 13], 12, |s| {
            seen.push(s);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [0, 11, 13]);
    }
    #[test]
    fn drain_reports_the_first_error_after_waiting_for_every_stream() {
        let mut seen = Vec::new();
        let result = drain_set(&[5, 6, 7], 0, |s| {
            seen.push(s);
            if s == 6 { Err(crate::Error::ContextPoisoned) } else { Ok(()) }
        });
        assert!(matches!(result, Err(crate::Error::ContextPoisoned)));
        assert_eq!(seen, [0, 5, 6, 7]);
    }
}
