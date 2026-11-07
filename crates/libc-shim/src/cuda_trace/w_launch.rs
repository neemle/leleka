//! Moved out of the parent module by STRA-338: fn w_launch, fn w_get_function, fn w_begin_capture, fn w_end_capture,
//! fn interpose.

#[allow(unused_imports)]
use super::*;

/// The arguments of one `cuLaunchKernel` call.
struct LaunchArgs {
    function: usize,
    grid: [usize; 3],
    block: [usize; 3],
    smem: usize,
    stream: usize,
    params: usize,
    extra: usize,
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
    let (grid, block) = ([gx, gy, gz], [bx, by, bz]);
    let args = LaunchArgs {
        function: f,
        grid,
        block,
        smem,
        stream,
        params,
        extra,
    };
    unsafe { traced_launch(&args) }
}

type Launch = unsafe extern "C" fn(
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) -> c_int;

/// The driver's own `cuLaunchKernel`, which `interpose` stored in slot 17.
fn real_launch() -> Launch {
    // SAFETY: slot 17 holds cuLaunchKernel.
    unsafe { std::mem::transmute(REAL[17].load(Ordering::Relaxed)) }
}

/// Records the launch, calls the driver, queues the completion callback and reports a failure.
unsafe fn traced_launch(args: &LaunchArgs) -> c_int {
    let real = real_launch();
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    let seq = push(launch_entry(args));
    let (f, [gx, gy, gz], [bx, by, bz]) = (args.function, args.grid, args.block);
    let code = unsafe {
        real(
            f,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            args.smem,
            args.stream,
            args.params,
            args.extra,
        )
    };
    if code == 0 {
        queue_callback(args.stream, seq);
    }
    report_launch(args, code);
    code
}

fn launch_entry(args: &LaunchArgs) -> Entry {
    let u = |v: usize| v as u32;
    let (grid, block) = (args.grid.map(u), args.block.map(u));
    Entry {
        a: args.function,
        grid,
        block,
        smem: u(args.smem),
        stream: args.stream,
        ..blank("kernel")
    }
}

fn kernel_name(function: usize) -> String {
    lock().names.get(&function).cloned().unwrap_or_default()
}

/// Reports a failed launch, or a failure of the per-launch synchronization when that is switched on.
fn report_launch(args: &LaunchArgs, code: c_int) {
    let stream = args.stream;
    if code != 0 {
        let name = kernel_name(args.function);
        failed(&format!("cuLaunchKernel({name})"), code, Some(stream));
    } else if SYNC.load(Ordering::Relaxed)
        && let Some(sync) = real_stream_synchronize()
    {
        // SAFETY: the stream handle is the caller's own (0 is the legacy stream).
        let after = unsafe { sync(stream) };
        report_synchronized(args, after);
    }
}

fn report_synchronized(args: &LaunchArgs, after: c_int) {
    if after == 0 {
        synced(Some(args.stream));
    } else {
        let name = kernel_name(args.function);
        failed(
            &format!("cuStreamSynchronize right after cuLaunchKernel({name})"),
            after,
            Some(args.stream),
        );
    }
}

pub(super) unsafe extern "C" fn w_get_function(out: usize, module: usize, name: usize) -> c_int {
    // SAFETY: slot 18 holds cuModuleGetFunction.
    let real: unsafe extern "C" fn(usize, usize, usize) -> c_int =
        unsafe { std::mem::transmute(REAL[18].load(Ordering::Relaxed)) };
    let code = unsafe { real(out, module, name) };
    if code == 0 && out != 0 && name != 0 {
        // SAFETY: on success the driver wrote the handle; `name` is the caller's NUL-terminated string.
        let (function, text) = unsafe {
            (
                *(out as *const usize),
                CStr::from_ptr(name as *const c_char)
                    .to_string_lossy()
                    .into_owned(),
            )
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

/// The driver entry points that are interposed: the symbol, its slot in `REAL` and the wrapper.
const HOOKS: [(&[u8], usize, *const ()); 22] = [
    (b"cuCtxSynchronize", 0, w_ctx_sync as *const ()),
    (b"cuStreamSynchronize", 1, w_stream_sync as *const ()),
    (b"cuEventSynchronize", 2, w_event_sync as *const ()),
    (b"cuEventQuery", 3, w_event_query as *const ()),
    (b"cuStreamQuery", 4, w_stream_query as *const ()),
    (b"cuEventRecord", 5, w_event_record as *const ()),
    (b"cuStreamWaitEvent", 6, w_stream_wait_event as *const ()),
    (b"cuLaunchHostFunc", 7, w_host_func as *const ()),
    (b"cuMemcpyHtoDAsync_v2", 8, w_h2d_async as *const ()),
    (b"cuMemcpyDtoHAsync_v2", 9, w_d2h_async as *const ()),
    (b"cuMemcpyAsync", 10, w_copy_async as *const ()),
    (b"cuMemsetD8Async", 11, w_set_async as *const ()),
    (b"cuMemcpyHtoD_v2", 12, w_h2d as *const ()),
    (b"cuMemcpyDtoH_v2", 13, w_d2h as *const ()),
    (b"cuMemcpyDtoD_v2", 14, w_d2d as *const ()),
    (b"cuMemsetD8_v2", 15, w_set as *const ()),
    (b"cuMemcpyBatchAsync_v2", 21, w_batch_async as *const ()),
    (b"cuGraphLaunch", 16, w_graph_launch as *const ()),
    (b"cuLaunchKernel", 17, w_launch as *const ()),
    (b"cuModuleGetFunction", 18, w_get_function as *const ()),
    (b"cuStreamBeginCapture_v2", 19, w_begin_capture as *const ()),
    (b"cuStreamEndCapture", 20, w_end_capture as *const ()),
];

/// The wrapper and the `REAL` slot of `symbol`, if it is one of the interposed entry points.
fn hook_of(symbol: &CStr) -> Option<(usize, usize)> {
    let bytes = symbol.to_bytes();
    HOOKS
        .iter()
        .find(|hook| hook.0 == bytes)
        .map(|hook| (hook.1, hook.2 as usize))
}

/// `dlsym` hook: the wrapper for `symbol` when tracing is on and `handle` is the driver, otherwise `real`.
pub(crate) fn interpose(handle: *mut c_void, symbol: &CStr, real: *mut c_void) -> *mut c_void {
    if !enabled() || real.is_null() || handle != nvcuda() {
        return real;
    }
    let Some((slot, wrapper)) = hook_of(symbol) else {
        return real;
    };
    REAL[slot].store(real as usize, Ordering::Relaxed);
    wrapper as *mut c_void
}
