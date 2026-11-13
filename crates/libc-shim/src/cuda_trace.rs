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
//! `CUDA_LAUNCH_BLOCKING=1` is not an option on the laptop (host callbacks and polling kernels deadlock), so this is
//! the non-blocking replacement. Off by default: nothing is interposed unless the variable is set.
#![cfg(windows)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

const RING: usize = 16384;
const NOT_READY: c_int = 600;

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

macro_rules! plain {
    ($fname:ident, $slot:expr, $op:literal, $stream:expr, $on_ok:expr, ($($a:ident),*)) => {
        unsafe extern "C" fn $fname($($a: usize),*) -> c_int {
            // SAFETY: the slot holds the driver's own address for this symbol, of this arity (usize stands for every
            // pointer-sized or narrower integer argument on the Win64 ABI).
            let real: unsafe extern "C" fn($($a: usize),*) -> c_int =
                unsafe { std::mem::transmute(REAL[$slot].load(Ordering::Relaxed)) };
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

plain!(
    w_ctx_sync,
    0,
    "cuCtxSynchronize",
    None,
    |_s: Option<usize>| synced(None),
    ()
);
plain!(
    w_stream_sync,
    1,
    "cuStreamSynchronize",
    Some(a0),
    |s| synced(s),
    (a0)
);
plain!(w_event_sync, 2, "cuEventSynchronize", None, nothing, (a0));
plain!(w_event_query, 3, "cuEventQuery", None, nothing, (a0));
plain!(
    w_stream_query,
    4,
    "cuStreamQuery",
    Some(a0),
    |s| synced(s),
    (a0)
);
plain!(
    w_event_record,
    5,
    "cuEventRecord",
    Some(a1),
    nothing,
    (a0, a1)
);
plain!(
    w_stream_wait_event,
    6,
    "cuStreamWaitEvent",
    Some(a0),
    nothing,
    (a0, a1, a2)
);
plain!(
    w_host_func,
    7,
    "cuLaunchHostFunc",
    Some(a0),
    nothing,
    (a0, a1, a2)
);

macro_rules! copy {
    (
        $fname:ident, $slot:expr, $op:literal, $kind:literal, $stream:expr, $sync:expr, ($($a:ident),*),
        $dst:expr, $src:expr, $n:expr
    ) => {
        unsafe extern "C" fn $fname($($a: usize),*) -> c_int {
            let real: unsafe extern "C" fn($($a: usize),*) -> c_int =
                unsafe { std::mem::transmute(REAL[$slot].load(Ordering::Relaxed)) };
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

copy!(
    w_h2d_async,
    8,
    "cuMemcpyHtoDAsync_v2",
    "h2d-async",
    a3,
    false,
    (a0, a1, a2, a3),
    a0,
    a1,
    a2
);
copy!(
    w_d2h_async,
    9,
    "cuMemcpyDtoHAsync_v2",
    "d2h-async",
    a3,
    false,
    (a0, a1, a2, a3),
    a0,
    a1,
    a2
);
copy!(
    w_copy_async,
    10,
    "cuMemcpyAsync",
    "copy-async",
    a3,
    false,
    (a0, a1, a2, a3),
    a0,
    a1,
    a2
);
copy!(
    w_set_async,
    11,
    "cuMemsetD8Async",
    "set",
    a3,
    false,
    (a0, a1, a2, a3),
    a0,
    a1,
    a2
);
copy!(
    w_h2d,
    12,
    "cuMemcpyHtoD_v2",
    "h2d",
    0,
    true,
    (a0, a1, a2),
    a0,
    a1,
    a2
);
copy!(
    w_d2h,
    13,
    "cuMemcpyDtoH_v2",
    "d2h",
    0,
    true,
    (a0, a1, a2),
    a0,
    a1,
    a2
);
copy!(
    w_d2d,
    14,
    "cuMemcpyDtoD_v2",
    "d2d",
    0,
    true,
    (a0, a1, a2),
    a0,
    a1,
    a2
);
copy!(
    w_set,
    15,
    "cuMemsetD8_v2",
    "set",
    0,
    true,
    (a0, a1, a2),
    a0,
    a1,
    a2
);
// cuMemcpyBatchAsync_v2(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream): the batched PCIe copy of a
// verify window (driver 617.42 on the RTX 3080 laptop faults on it from page-locked memory, docs/windows.md "PCIe tier
// on the laptop")
copy!(
    w_batch_async,
    21,
    "cuMemcpyBatchAsync_v2",
    "batch-async",
    a7,
    false,
    (a0, a1, a2, a3, a4, a5, a6, a7),
    a0,
    a1,
    a3
);

#[cfg(test)]
mod tests;

mod trace_state;
#[allow(unused_imports)]
pub use trace_state::*;
mod launch_interposers;
#[allow(unused_imports)]
pub use launch_interposers::*;
