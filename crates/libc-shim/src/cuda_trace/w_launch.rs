//! Moved out of the parent module by STRA-338: fn w_launch, fn w_get_function, fn w_begin_capture, fn w_end_capture, fn interpose.

#[allow(unused_imports)]
use super::*;


#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn w_launch(f: usize, gx: usize, gy: usize, gz: usize, bx: usize, by: usize, bz: usize, smem: usize, stream: usize, params: usize, extra: usize) -> c_int {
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

pub(super) unsafe extern "C" fn w_get_function(out: usize, module: usize, name: usize) -> c_int {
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

pub(super) unsafe extern "C" fn w_begin_capture(a0: usize, a1: usize) -> c_int {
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

pub(super) unsafe extern "C" fn w_end_capture(a0: usize, a1: usize) -> c_int {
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
