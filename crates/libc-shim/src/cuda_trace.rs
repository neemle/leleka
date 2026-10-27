//! Launch and error trace for the CUDA Driver API on Windows (`LELEKA_BRINGUP_TRACE`).
//!
//! Every CUDA-facing module of the workspace resolves its `cu*` entry points with `dlsym` (this crate stands in for
//! it on Windows). When `LELEKA_BRINGUP_TRACE` is set, [`interpose`] hands back a thin wrapper for the launch, copy and
//! synchronization entries instead of the driver's own address. A wrapper calls the real entry, never blocks and never
//! adds a synchronization of its own; it only
//!
//! * records every kernel launch, graph launch, memcpy and memset in a ring (name of the kernel from
//!   `cuModuleGetFunction`, grid, block, dynamic shared bytes, stream);
//! * remembers, per stream, the sequence number of the last successful synchronization;
//! * on the first non-zero return code prints the operation, the numeric code, `cuGetErrorName` / `cuGetErrorString`
//!   and the launches that were queued since the last successful synchronization of that stream (the failing
//!   operation is one of them, because CUDA reports a kernel fault at the next synchronizing call), then a shorter
//!   line for every later failure.
//!
//! `CUDA_LAUNCH_BLOCKING=1` is not an option on the laptop (host callbacks and polling kernels deadlock), so this is the
//! non-blocking replacement. Off by default: nothing is interposed unless the variable is set.
#![cfg(windows)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

const RING: usize = 16384;
const NOT_READY: c_int = 600;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_BRINGUP_TRACE").is_some())
}

#[derive(Clone, Copy)]
struct Entry {
    seq: u64,
    kind: &'static str,
    /// kernel function handle, or the copy destination
    a: usize,
    /// copy source / memset value / graph handle
    b: usize,
    /// copy bytes
    n: u64,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    stream: usize,
    captured: bool,
}

struct State {
    ring: Vec<Option<Entry>>,
    next: u64,
    names: HashMap<usize, String>,
    /// last successful synchronization per stream (0 = the legacy stream), and of the whole context
    stream_ok: HashMap<usize, u64>,
    ctx_ok: u64,
    capturing: HashMap<usize, bool>,
    failures: u32,
    /// streams seen by the completion callbacks (index = position)
    streams: Vec<usize>,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(State {
            ring: vec![None; RING],
            next: 1,
            names: HashMap::new(),
            stream_ok: HashMap::new(),
            ctx_ok: 0,
            capturing: HashMap::new(),
            failures: 0,
            streams: Vec::new(),
        })
    })
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

const SLOTS: usize = 24;
static REAL: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static GRAPH_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static REPORTED: AtomicBool = AtomicBool::new(false);
/// While set, every kernel launch is followed by a `cuStreamSynchronize` of its stream (see [`set_sync`]).
static SYNC: AtomicBool = AtomicBool::new(false);
/// While set, a host callback is queued behind every recorded operation; the callbacks run in stream order, so after a
/// device fault the last one that ran names the last operation that completed (the next one on that stream is the
/// faulting one). Needs no synchronization of its own.
static CALLBACKS: AtomicBool = AtomicBool::new(false);
const STREAM_SLOTS: usize = 16;
static DONE: [AtomicU64; STREAM_SLOTS] = [const { AtomicU64::new(0) }; STREAM_SLOTS];

unsafe extern "C" fn done_callback(argument: *mut c_void) {
    let value = argument as usize as u64;
    DONE[(value >> 56) as usize % STREAM_SLOTS].fetch_max(value & ((1 << 56) - 1), Ordering::Relaxed);
}

/// Queue the completion callback of operation `seq` on `stream`.
fn queue_callback(stream: usize, seq: u64) {
    if !CALLBACKS.load(Ordering::Relaxed) {
        return;
    }
    type HostFunc = unsafe extern "C" fn(usize, usize, usize) -> c_int;
    static F: OnceLock<usize> = OnceLock::new();
    let address = *F.get_or_init(|| {
        // SAFETY: valid module handle and NUL-terminated symbol name.
        unsafe { GetProcAddress(nvcuda() as _, c"cuLaunchHostFunc".as_ptr().cast()).map_or(0, |f| f as usize) }
    });
    if address == 0 {
        return;
    }
    let index = {
        let mut s = lock();
        match s.streams.iter().position(|&x| x == stream) {
            Some(i) => i,
            None if s.streams.len() < STREAM_SLOTS => {
                s.streams.push(stream);
                s.streams.len() - 1
            }
            None => return,
        }
    };
    // SAFETY: the address is the driver's cuLaunchHostFunc; the callback only stores to an atomic.
    let real: HostFunc = unsafe { std::mem::transmute(address) };
    let _ = unsafe { real(stream, done_callback as *const () as usize, ((index as u64) << 56 | seq) as usize) };
}

/// Switch the per-launch synchronization on or off. It is only ever on when `LELEKA_BRINGUP_TRACE` and
/// `LELEKA_CUDA_TRACE_SYNC` are both set, and the runtime turns it on only around the prompt (prefill) forward: the
/// decode windows launch polling kernels that a per-launch synchronization would deadlock, exactly like
/// `CUDA_LAUNCH_BLOCKING`. Returns whether it is now on.
pub fn set_sync(on: bool) -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    static CALLBACK_ALLOWED: OnceLock<bool> = OnceLock::new();
    let allowed = *ALLOWED.get_or_init(|| enabled() && std::env::var_os("LELEKA_CUDA_TRACE_SYNC").is_some());
    let callbacks = *CALLBACK_ALLOWED.get_or_init(|| enabled() && std::env::var_os("LELEKA_CUDA_TRACE_CALLBACKS").is_some());
    SYNC.store(on && allowed, Ordering::Relaxed);
    CALLBACKS.store(on && callbacks, Ordering::Relaxed);
    on && (allowed || callbacks)
}

fn real_stream_synchronize() -> Option<unsafe extern "C" fn(usize) -> c_int> {
    static F: OnceLock<usize> = OnceLock::new();
    let address = *F.get_or_init(|| {
        let slot = REAL[1].load(Ordering::Relaxed);
        if slot != 0 {
            return slot;
        }
        // SAFETY: valid module handle and NUL-terminated symbol name.
        unsafe { GetProcAddress(nvcuda() as _, c"cuStreamSynchronize".as_ptr().cast()).map_or(0, |f| f as usize) }
    });
    // SAFETY: the address is the driver's cuStreamSynchronize.
    (address != 0).then(|| unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(usize) -> c_int>(address) })
}

fn nvcuda() -> *mut c_void {
    // SAFETY: NUL-terminated literal; GetModuleHandleA does not take a reference.
    unsafe { GetModuleHandleA(c"nvcuda.dll".as_ptr().cast()) as *mut c_void }
}

fn error_text(code: c_int) -> String {
    type Get = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;
    let module = nvcuda();
    let lookup = |name: &CStr| -> Option<Get> {
        // SAFETY: valid module handle and symbol name; the symbol has this exact signature in the driver.
        unsafe { GetProcAddress(module as _, name.as_ptr().cast()).map(|f| std::mem::transmute::<_, Get>(f)) }
    };
    let text = |f: Option<Get>| -> String {
        let Some(f) = f else { return "?".into() };
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: out pointer is valid; on success the driver returns a static NUL-terminated string.
        if unsafe { f(code, &mut p) } == 0 && !p.is_null() {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            "?".into()
        }
    };
    format!("{} ({})", text(lookup(c"cuGetErrorName")), text(lookup(c"cuGetErrorString")))
}

fn describe(state: &State, e: &Entry) -> String {
    let c = if e.captured { " [capture]" } else { "" };
    match e.kind {
        "kernel" => format!(
            "#{} kernel {} grid {}x{}x{} block {}x{}x{} smem {} stream {:#x}{}",
            e.seq,
            state.names.get(&e.a).map(String::as_str).unwrap_or("?"),
            e.grid[0], e.grid[1], e.grid[2], e.block[0], e.block[1], e.block[2], e.smem, e.stream, c
        ),
        "graph" => format!("#{} graph-launch exec {:#x} stream {:#x}", e.seq, e.a, e.stream),
        "batch-async" => format!("#{} batch-async copies {} dsts {:#x} srcs {:#x} stream {:#x}{}", e.seq, e.n, e.a, e.b, e.stream, c),
        "set" => format!("#{} memset dst {:#x} value {:#x} bytes {} stream {:#x}{}", e.seq, e.a, e.b & 0xff, e.n, e.stream, c),
        k => format!("#{} {} dst {:#x} src {:#x} bytes {} stream {:#x}{}", e.seq, k, e.a, e.b, e.n, e.stream, c),
    }
}

fn push(e: Entry) -> u64 {
    let mut s = lock();
    let seq = s.next;
    s.next += 1;
    let captured = s.capturing.get(&e.stream).copied().unwrap_or(false);
    s.ring[(seq as usize) % RING] = Some(Entry { seq, captured, ..e });
    seq
}

fn blank(kind: &'static str) -> Entry {
    Entry { seq: 0, kind, a: 0, b: 0, n: 0, grid: [0; 3], block: [0; 3], smem: 0, stream: 0, captured: false }
}

/// A non-zero return (`stream` is the stream the failing call synchronizes or was issued on, 0 if unknown).
fn failed(op: &str, code: c_int, stream: Option<usize>) {
    let text = error_text(code);
    let mut s = lock();
    s.failures += 1;
    if s.failures > 40 {
        return;
    }
    eprintln!("CUDA-TRACE failure: {op} returned {code} {text}");
    if REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    if CALLBACKS.load(Ordering::Relaxed) || DONE.iter().any(|d| d.load(Ordering::Relaxed) != 0) {
        for (index, st) in s.streams.clone().into_iter().enumerate() {
            let done = DONE[index].load(Ordering::Relaxed);
            let next = (done + 1..s.next).find_map(|q| s.ring[(q as usize) % RING].filter(|e| e.seq == q && e.stream == st));
            eprintln!("CUDA-TRACE stream {st:#x}: last completed operation #{done}, the next one queued on it (the fault is at or after it): {}",
                next.map_or_else(|| "none".to_string(), |e| describe(&s, &e)));
        }
    }
    let newest = s.next.saturating_sub(1);
    let from = match stream {
        Some(st) => s.stream_ok.get(&st).copied().unwrap_or(0).max(s.ctx_ok),
        None => s.ctx_ok,
    };
    let oldest = newest.saturating_sub(RING as u64 - 1).max(1);
    let begin = (from + 1).max(oldest);
    let pending = newest.saturating_sub(from);
    eprintln!(
        "CUDA-TRACE launches so far {} (graph launches {}), operations queued since the last successful synchronization of this stream: {}{}",
        LAUNCHES.load(Ordering::Relaxed),
        GRAPH_LAUNCHES.load(Ordering::Relaxed),
        pending,
        if begin > from + 1 { " (older ones fell out of the ring)" } else { "" }
    );
    let list: Vec<Entry> = (begin..=newest).filter_map(|q| s.ring[(q as usize) % RING].filter(|e| e.seq == q)).collect();
    let head = 40usize;
    let tail = 40usize;
    for (i, e) in list.iter().enumerate() {
        if i < head || i + tail >= list.len() {
            eprintln!("CUDA-TRACE   {}", describe(&s, e));
        } else if i == head {
            eprintln!("CUDA-TRACE   ... {} more ...", list.len() - head - tail);
        }
    }
}

fn synced(stream: Option<usize>) {
    let mut s = lock();
    let newest = s.next.saturating_sub(1);
    match stream {
        Some(st) => {
            s.stream_ok.insert(st, newest);
        }
        None => s.ctx_ok = newest,
    }
}

macro_rules! plain {
    ($fname:ident, $slot:expr, $op:literal, $stream:expr, $on_ok:expr, ($($a:ident),*)) => {
        unsafe extern "C" fn $fname($($a: usize),*) -> c_int {
            // SAFETY: the slot holds the driver's own address for this symbol, of this arity (usize stands for every
            // pointer-sized or narrower integer argument on the Win64 ABI).
            let real: unsafe extern "C" fn($($a: usize),*) -> c_int = unsafe { std::mem::transmute(REAL[$slot].load(Ordering::Relaxed)) };
            let code = unsafe { real($($a),*) };
            let stream: Option<usize> = $stream;
            if code != 0 && !(code == NOT_READY && $op.ends_with("Query")) {
                failed($op, code, stream);
            } else if code == 0 {
                $on_ok(stream);
            }
            code
        }
    };
}

fn nothing(_: Option<usize>) {}

plain!(w_ctx_sync, 0, "cuCtxSynchronize", None, |_s: Option<usize>| synced(None), ());
plain!(w_stream_sync, 1, "cuStreamSynchronize", Some(a0), |s| synced(s), (a0));
plain!(w_event_sync, 2, "cuEventSynchronize", None, nothing, (a0));
plain!(w_event_query, 3, "cuEventQuery", None, nothing, (a0));
plain!(w_stream_query, 4, "cuStreamQuery", Some(a0), |s| synced(s), (a0));
plain!(w_event_record, 5, "cuEventRecord", Some(a1), nothing, (a0, a1));
plain!(w_stream_wait_event, 6, "cuStreamWaitEvent", Some(a0), nothing, (a0, a1, a2));
plain!(w_host_func, 7, "cuLaunchHostFunc", Some(a0), nothing, (a0, a1, a2));

macro_rules! copy {
    ($fname:ident, $slot:expr, $op:literal, $kind:literal, $stream:expr, $sync:expr, ($($a:ident),*), $dst:expr, $src:expr, $n:expr) => {
        unsafe extern "C" fn $fname($($a: usize),*) -> c_int {
            let real: unsafe extern "C" fn($($a: usize),*) -> c_int = unsafe { std::mem::transmute(REAL[$slot].load(Ordering::Relaxed)) };
            let stream: usize = $stream;
            let seq = push(Entry { a: $dst, b: $src, n: $n as u64, stream, ..blank($kind) });
            let code = unsafe { real($($a),*) };
            if code == 0 {
                queue_callback(stream, seq);
            }
            if code != 0 {
                failed($op, code, Some(stream));
            } else if $sync {
                synced(Some(stream));
            }
            code
        }
    };
}

copy!(w_h2d_async, 8, "cuMemcpyHtoDAsync_v2", "h2d-async", a3, false, (a0, a1, a2, a3), a0, a1, a2);
copy!(w_d2h_async, 9, "cuMemcpyDtoHAsync_v2", "d2h-async", a3, false, (a0, a1, a2, a3), a0, a1, a2);
copy!(w_copy_async, 10, "cuMemcpyAsync", "copy-async", a3, false, (a0, a1, a2, a3), a0, a1, a2);
copy!(w_set_async, 11, "cuMemsetD8Async", "set", a3, false, (a0, a1, a2, a3), a0, a1, a2);
copy!(w_h2d, 12, "cuMemcpyHtoD_v2", "h2d", 0, true, (a0, a1, a2), a0, a1, a2);
copy!(w_d2h, 13, "cuMemcpyDtoH_v2", "d2h", 0, true, (a0, a1, a2), a0, a1, a2);
copy!(w_d2d, 14, "cuMemcpyDtoD_v2", "d2d", 0, true, (a0, a1, a2), a0, a1, a2);
copy!(w_set, 15, "cuMemsetD8_v2", "set", 0, true, (a0, a1, a2), a0, a1, a2);
// cuMemcpyBatchAsync_v2(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream): the batched PCIe copy of a verify window
// (driver 617.42 on the RTX 3080 laptop faults on it from page-locked memory, docs/windows.md "PCIe tier on the laptop")
copy!(w_batch_async, 21, "cuMemcpyBatchAsync_v2", "batch-async", a7, false, (a0, a1, a2, a3, a4, a5, a6, a7), a0, a1, a3);

unsafe extern "C" fn w_graph_launch(a0: usize, a1: usize) -> c_int {
    // SAFETY: slot 16 holds cuGraphLaunch.
    let real: unsafe extern "C" fn(usize, usize) -> c_int = unsafe { std::mem::transmute(REAL[16].load(Ordering::Relaxed)) };
    GRAPH_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    push(Entry { a: a0, stream: a1, ..blank("graph") });
    let code = unsafe { real(a0, a1) };
    if code != 0 {
        failed("cuGraphLaunch", code, Some(a1));
    }
    code
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn w_launch(f: usize, gx: usize, gy: usize, gz: usize, bx: usize, by: usize, bz: usize, smem: usize, stream: usize, params: usize, extra: usize) -> c_int {
    type Launch = unsafe extern "C" fn(usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> c_int;
    // SAFETY: slot 17 holds cuLaunchKernel.
    let real: Launch = unsafe { std::mem::transmute(REAL[17].load(Ordering::Relaxed)) };
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    let u = |v: usize| v as u32;
    let seq = push(Entry { a: f, grid: [u(gx), u(gy), u(gz)], block: [u(bx), u(by), u(bz)], smem: u(smem), stream, ..blank("kernel") });
    let code = unsafe { real(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra) };
    if code == 0 {
        queue_callback(stream, seq);
    }
    if code != 0 {
        let name = lock().names.get(&f).cloned().unwrap_or_default();
        failed(&format!("cuLaunchKernel({name})"), code, Some(stream));
    } else if SYNC.load(Ordering::Relaxed)
        && let Some(sync) = real_stream_synchronize()
    {
        // SAFETY: the stream handle is the caller's own (0 is the legacy stream).
        let after = unsafe { sync(stream) };
        if after == 0 {
            synced(Some(stream));
        } else {
            let name = lock().names.get(&f).cloned().unwrap_or_default();
            failed(&format!("cuStreamSynchronize right after cuLaunchKernel({name})"), after, Some(stream));
        }
    }
    code
}

unsafe extern "C" fn w_get_function(out: usize, module: usize, name: usize) -> c_int {
    // SAFETY: slot 18 holds cuModuleGetFunction.
    let real: unsafe extern "C" fn(usize, usize, usize) -> c_int = unsafe { std::mem::transmute(REAL[18].load(Ordering::Relaxed)) };
    let code = unsafe { real(out, module, name) };
    if code == 0 && out != 0 && name != 0 {
        // SAFETY: on success the driver wrote the handle; `name` is the caller's NUL-terminated string.
        let (function, text) = unsafe { (*(out as *const usize), CStr::from_ptr(name as *const c_char).to_string_lossy().into_owned()) };
        lock().names.insert(function, text);
    } else if code != 0 {
        failed("cuModuleGetFunction", code, None);
    }
    code
}

unsafe extern "C" fn w_begin_capture(a0: usize, a1: usize) -> c_int {
    // SAFETY: slot 19 holds cuStreamBeginCapture_v2.
    let real: unsafe extern "C" fn(usize, usize) -> c_int = unsafe { std::mem::transmute(REAL[19].load(Ordering::Relaxed)) };
    let code = unsafe { real(a0, a1) };
    if code == 0 {
        lock().capturing.insert(a0, true);
    } else {
        failed("cuStreamBeginCapture_v2", code, Some(a0));
    }
    code
}

unsafe extern "C" fn w_end_capture(a0: usize, a1: usize) -> c_int {
    // SAFETY: slot 20 holds cuStreamEndCapture.
    let real: unsafe extern "C" fn(usize, usize) -> c_int = unsafe { std::mem::transmute(REAL[20].load(Ordering::Relaxed)) };
    let code = unsafe { real(a0, a1) };
    lock().capturing.insert(a0, false);
    if code != 0 {
        failed("cuStreamEndCapture", code, Some(a0));
    }
    code
}

/// `dlsym` hook: the wrapper for `symbol` when tracing is on and `handle` is the driver, otherwise `real`.
pub(crate) fn interpose(handle: *mut c_void, symbol: &CStr, real: *mut c_void) -> *mut c_void {
    if !enabled() || real.is_null() || handle != nvcuda() {
        return real;
    }
    let (slot, wrapper): (usize, usize) = match symbol.to_bytes() {
        b"cuCtxSynchronize" => (0, w_ctx_sync as *const () as usize),
        b"cuStreamSynchronize" => (1, w_stream_sync as *const () as usize),
        b"cuEventSynchronize" => (2, w_event_sync as *const () as usize),
        b"cuEventQuery" => (3, w_event_query as *const () as usize),
        b"cuStreamQuery" => (4, w_stream_query as *const () as usize),
        b"cuEventRecord" => (5, w_event_record as *const () as usize),
        b"cuStreamWaitEvent" => (6, w_stream_wait_event as *const () as usize),
        b"cuLaunchHostFunc" => (7, w_host_func as *const () as usize),
        b"cuMemcpyHtoDAsync_v2" => (8, w_h2d_async as *const () as usize),
        b"cuMemcpyDtoHAsync_v2" => (9, w_d2h_async as *const () as usize),
        b"cuMemcpyAsync" => (10, w_copy_async as *const () as usize),
        b"cuMemsetD8Async" => (11, w_set_async as *const () as usize),
        b"cuMemcpyHtoD_v2" => (12, w_h2d as *const () as usize),
        b"cuMemcpyDtoH_v2" => (13, w_d2h as *const () as usize),
        b"cuMemcpyDtoD_v2" => (14, w_d2d as *const () as usize),
        b"cuMemsetD8_v2" => (15, w_set as *const () as usize),
        b"cuMemcpyBatchAsync_v2" => (21, w_batch_async as *const () as usize),
        b"cuGraphLaunch" => (16, w_graph_launch as *const () as usize),
        b"cuLaunchKernel" => (17, w_launch as *const () as usize),
        b"cuModuleGetFunction" => (18, w_get_function as *const () as usize),
        b"cuStreamBeginCapture_v2" => (19, w_begin_capture as *const () as usize),
        b"cuStreamEndCapture" => (20, w_end_capture as *const () as usize),
        _ => return real,
    };
    REAL[slot].store(real as usize, Ordering::Relaxed);
    wrapper as *mut c_void
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untouched_symbols_and_foreign_handles_pass_through() {
        let marker = 0x1234usize as *mut c_void;
        assert_eq!(interpose(std::ptr::null_mut(), c"cuLaunchKernel", marker), marker);
        assert_eq!(interpose(marker, c"cuLaunchKernel", marker), marker);
        assert_eq!(interpose(nvcuda(), c"cuInit", marker), marker);
    }

    #[test]
    fn a_batched_copy_is_described_by_its_count_and_stream() {
        let s = State { ring: vec![None; 4], next: 1, names: HashMap::new(), stream_ok: HashMap::new(), ctx_ok: 0, capturing: HashMap::new(), failures: 0, streams: Vec::new() };
        let e = Entry { seq: 9, a: 0x1000, b: 0x2000, n: 21, stream: 0x30, ..blank("batch-async") };
        assert_eq!(describe(&s, &e), "#9 batch-async copies 21 dsts 0x1000 srcs 0x2000 stream 0x30");
    }

    #[test]
    fn the_ring_describes_a_kernel_by_name() {
        let mut s = State { ring: vec![None; 4], next: 1, names: HashMap::new(), stream_ok: HashMap::new(), ctx_ok: 0, capturing: HashMap::new(), failures: 0, streams: Vec::new() };
        s.names.insert(7, "k_moe".into());
        let e = Entry { seq: 3, a: 7, grid: [2, 1, 1], block: [128, 1, 1], smem: 4096, stream: 0x10, ..blank("kernel") };
        assert_eq!(describe(&s, &e), "#3 kernel k_moe grid 2x1x1 block 128x1x1 smem 4096 stream 0x10");
    }
}
