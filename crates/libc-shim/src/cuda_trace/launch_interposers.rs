//! The interposed `cuLaunchKernel`, `cuModuleGetFunction` and stream-capture entries (`w_launch`, `w_get_function`,
//! `w_begin_capture`, `w_end_capture`) and the `interpose` lookup that hands them out when the trace is on.

use super::{
    CStr, Entry, LAUNCHES, Ordering, REAL, SYNC, blank, c_char, c_int, c_void, enabled, failed, lock, nvcuda, push,
    queue_callback, real_stream_synchronize, synced, w_batch_async, w_copy_async, w_ctx_sync, w_d2d, w_d2h, w_d2h_async,
    w_event_query, w_event_record, w_event_sync, w_graph_launch, w_h2d, w_h2d_async, w_host_func, w_set, w_set_async,
    w_stream_query, w_stream_sync, w_stream_wait_event,
};

type Launch =
    unsafe extern "C" fn(usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> c_int;

fn launch_entry(f: usize, grid: [usize; 3], block: [usize; 3], smem: usize, stream: usize) -> Entry {
    let u = |v: usize| v as u32;
    let (grid, block) = (grid.map(u), block.map(u));
    Entry { a: f, grid, block, smem: u(smem), stream, ..blank("kernel") }
}

fn kernel_name(f: usize) -> String {
    lock().names.get(&f).cloned().unwrap_or_default()
}

/// The report after a launch: the failure, or (with the per-launch synchronization on) the synchronization result.
fn after_launch(code: c_int, f: usize, stream: usize) {
    if code != 0 {
        failed(&format!("cuLaunchKernel({})", kernel_name(f)), code, Some(stream));
    } else if SYNC.load(Ordering::Relaxed)
        && let Some(sync) = real_stream_synchronize()
    {
        // SAFETY: the stream handle is the caller's own (0 is the legacy stream).
        let after = unsafe { sync(stream) };
        if after == 0 {
            synced(Some(stream));
        } else {
            let op = format!("cuStreamSynchronize right after cuLaunchKernel({})", kernel_name(f));
            failed(&op, after, Some(stream));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn w_launch(
    f: usize,
    gx: usize,
    gy: usize,
    gz: usize,
    bx: usize,
    by: usize,
    bz: usize,
    smem: usize,
    stream: usize,
    params: usize,
    extra: usize,
) -> c_int {
    // SAFETY: slot 17 holds cuLaunchKernel.
    let real: Launch = unsafe { std::mem::transmute(REAL[17].load(Ordering::Relaxed)) };
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    let seq = push(launch_entry(f, [gx, gy, gz], [bx, by, bz], smem, stream));
    let code = unsafe { real(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra) };
    if code == 0 {
        queue_callback(stream, seq);
    }
    after_launch(code, f, stream);
    code
}

pub(super) unsafe extern "C" fn w_get_function(out: usize, module: usize, name: usize) -> c_int {
    // SAFETY: slot 18 holds cuModuleGetFunction.
    let real: unsafe extern "C" fn(usize, usize, usize) -> c_int =
        unsafe { std::mem::transmute(REAL[18].load(Ordering::Relaxed)) };
    let code = unsafe { real(out, module, name) };
    if code == 0 && out != 0 && name != 0 {
        // SAFETY: on success the driver wrote the handle; `name` is the caller's NUL-terminated string.
        let (function, text) = unsafe {
            (*(out as *const usize), CStr::from_ptr(name as *const c_char).to_string_lossy().into_owned())
        };
        lock().names.insert(function, text);
    } else if code != 0 {
        failed("cuModuleGetFunction", code, None);
    }
    code
}

pub(super) unsafe extern "C" fn w_begin_capture(a0: usize, a1: usize) -> c_int {
    // SAFETY: slot 19 holds cuStreamBeginCapture_v2.
    let real: unsafe extern "C" fn(usize, usize) -> c_int =
        unsafe { std::mem::transmute(REAL[19].load(Ordering::Relaxed)) };
    let code = unsafe { real(a0, a1) };
    if code == 0 {
        lock().capturing.insert(a0, true);
    } else {
        failed("cuStreamBeginCapture_v2", code, Some(a0));
    }
    code
}

pub(super) unsafe extern "C" fn w_end_capture(a0: usize, a1: usize) -> c_int {
    // SAFETY: slot 20 holds cuStreamEndCapture.
    let real: unsafe extern "C" fn(usize, usize) -> c_int =
        unsafe { std::mem::transmute(REAL[20].load(Ordering::Relaxed)) };
    let code = unsafe { real(a0, a1) };
    lock().capturing.insert(a0, false);
    if code != 0 {
        failed("cuStreamEndCapture", code, Some(a0));
    }
    code
}

/// One interposed driver entry: its symbol, its slot in `REAL` and the wrapper that stands in for it.
struct Hook {
    name: &'static [u8],
    slot: usize,
    wrapper: *const (),
}

// SAFETY: the pointer is the address of a `'static` function; it is never written through.
unsafe impl Sync for Hook {}

macro_rules! hook {
    ($name:literal, $slot:expr, $wrapper:ident) => {
        Hook { name: $name, slot: $slot, wrapper: $wrapper as *const () }
    };
}

static HOOKS: [Hook; 22] = [
    hook!(b"cuCtxSynchronize", 0, w_ctx_sync),
    hook!(b"cuStreamSynchronize", 1, w_stream_sync),
    hook!(b"cuEventSynchronize", 2, w_event_sync),
    hook!(b"cuEventQuery", 3, w_event_query),
    hook!(b"cuStreamQuery", 4, w_stream_query),
    hook!(b"cuEventRecord", 5, w_event_record),
    hook!(b"cuStreamWaitEvent", 6, w_stream_wait_event),
    hook!(b"cuLaunchHostFunc", 7, w_host_func),
    hook!(b"cuMemcpyHtoDAsync_v2", 8, w_h2d_async),
    hook!(b"cuMemcpyDtoHAsync_v2", 9, w_d2h_async),
    hook!(b"cuMemcpyAsync", 10, w_copy_async),
    hook!(b"cuMemsetD8Async", 11, w_set_async),
    hook!(b"cuMemcpyHtoD_v2", 12, w_h2d),
    hook!(b"cuMemcpyDtoH_v2", 13, w_d2h),
    hook!(b"cuMemcpyDtoD_v2", 14, w_d2d),
    hook!(b"cuMemsetD8_v2", 15, w_set),
    hook!(b"cuMemcpyBatchAsync_v2", 21, w_batch_async),
    hook!(b"cuGraphLaunch", 16, w_graph_launch),
    hook!(b"cuLaunchKernel", 17, w_launch),
    hook!(b"cuModuleGetFunction", 18, w_get_function),
    hook!(b"cuStreamBeginCapture_v2", 19, w_begin_capture),
    hook!(b"cuStreamEndCapture", 20, w_end_capture),
];

/// `dlsym` hook: the wrapper for `symbol` when tracing is on and `handle` is the driver, otherwise `real`.
pub(crate) fn interpose(handle: *mut c_void, symbol: &CStr, real: *mut c_void) -> *mut c_void {
    if !enabled() || real.is_null() || handle != nvcuda() {
        return real;
    }
    let Some(hook) = HOOKS.iter().find(|hook| hook.name == symbol.to_bytes()) else {
        return real;
    };
    REAL[hook.slot].store(real as usize, Ordering::Relaxed);
    hook.wrapper as *mut c_void
}
