//! Device-to-device copy engine of the resident QSA index (libcuda via dlopen): synchronous and fenced copies of
//! checkpoint ranges, and an optional side stream that overlaps the prior-KV prefix copy with the layer compute.

use super::{Context, Error, NativeBatchWorkspace, Result, combine};
use std::ffi::c_void;
type Copy = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32;
type StreamCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type EventCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type EventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type StreamWait = unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> i32;
type StreamSync = unsafe extern "C" fn(*mut c_void) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void) -> i32;
/// The symbols of the side-stream prefix copy (`begin` / `wait_pending` / `cancel`), absent on a driver without them.
struct Side {
    stream_create: StreamCreate,
    event_create: EventCreate,
    event_record: EventRecord,
    stream_wait: StreamWait,
    stream_sync: StreamSync,
    stream_destroy: Destroy,
    event_destroy: Destroy,
}
pub(crate) struct Transfer {
    library: *mut c_void,
    copy: Copy,
    side: Option<Side>,
    handles: std::cell::Cell<Option<(usize, usize, usize)>>,
    pending: std::cell::Cell<bool>,
}
/// The exit code of a driver call as a result.
fn driver_code(operation: &'static str, code: i32) -> Result<()> {
    if code != 0 {
        return Err(Error::Driver { operation, code });
    }
    Ok(())
}
/// Poison the context after a failed copy; the workspace is dead with it.
fn poison_failed(c: &Context<'_>, w: &mut NativeBatchWorkspace<'_>) {
    w.mark_failed();
    c.poison();
    c.retain_driver()
}
/// Every range needs a nonzero size and addresses, and its source and destination must not overlap.
fn check_ranges(ranges: &[(u64, u64, usize)]) -> Result<()> {
    for (src, dst, n) in ranges {
        if *n == 0 || *src == 0 || *dst == 0 {
            return Err(Error::InvalidSize);
        }
        let se = src.checked_add(*n as u64).ok_or(Error::InvalidSize)?;
        let de = dst.checked_add(*n as u64).ok_or(Error::InvalidSize)?;
        if *src < de && *dst < se {
            return Err(Error::OutputAliasesInput);
        }
    }
    Ok(())
}
/// The side-stream symbols of `library`, or `None` when it lacks any of them.
fn load_side(library: *mut c_void) -> Option<Side> {
    let sym = |n: &std::ffi::CStr| -> *mut c_void { unsafe { libc::dlsym(library, n.as_ptr()) } };
    let (a, b, c, d, e, f, g) = (
        sym(c"cuStreamCreate"),
        sym(c"cuEventCreate"),
        sym(c"cuEventRecord"),
        sym(c"cuStreamWaitEvent"),
        sym(c"cuStreamSynchronize"),
        sym(c"cuStreamDestroy_v2"),
        sym(c"cuEventDestroy_v2"),
    );
    if [a, b, c, d, e, f, g].iter().any(|p| p.is_null()) {
        return None;
    }
    // SAFETY: the exact libcuda signatures of the seven calls; used only when all of them resolved.
    unsafe {
        Some(Side {
            stream_create: std::mem::transmute::<*mut c_void, StreamCreate>(a),
            event_create: std::mem::transmute::<*mut c_void, EventCreate>(b),
            event_record: std::mem::transmute::<*mut c_void, EventRecord>(c),
            stream_wait: std::mem::transmute::<*mut c_void, StreamWait>(d),
            stream_sync: std::mem::transmute::<*mut c_void, StreamSync>(e),
            stream_destroy: std::mem::transmute::<*mut c_void, Destroy>(f),
            event_destroy: std::mem::transmute::<*mut c_void, Destroy>(g),
        })
    }
}
impl Transfer {
    pub(crate) fn new() -> Result<Self> {
        // SAFETY: fixed libcuda ABI; no caller resolver or host pointer conversion. The handle is owned by `Transfer`
        // (closed in Drop, or on the missing-symbol path below).
        let library = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if library.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        // SAFETY: cuMemcpyAsync unified-address Linux64 signature.
        let p = unsafe { libc::dlsym(library, c"cuMemcpyAsync".as_ptr()) };
        // SAFETY: `library` is the handle just opened and not yet shared; closed once on this error path.
        if p.is_null() {
            unsafe { libc::dlclose(library) };
            return Err(Error::MissingSymbol("cuMemcpyAsync"));
        }
        // SAFETY: `Copy` is the exact cuMemcpyAsync(dst, src, bytes, stream) signature.
        let copy = unsafe { std::mem::transmute::<*mut c_void, Copy>(p) };
        let side = load_side(library);
        Ok(Self { library, copy, side, handles: std::cell::Cell::new(None), pending: std::cell::Cell::new(false) })
    }
    /// Whether `begin` can run (the driver exports the stream / event calls).
    pub(crate) fn can_overlap(&self) -> bool {
        self.side.is_some()
    }
    pub(crate) fn is_pending(&self) -> bool {
        self.pending.get()
    }
    /// Start `ranges` on a side stream that first waits for everything queued on the compute stream so far, without a
    /// host wait: the copy then runs under the compute stream's next kernels. `wait_pending` makes the compute stream
    /// wait for its end. Row "256k prefill gap" (docs/upstream-port-plan.md): the QSA layer's prior-KV prefix copy
    /// overlapped with the layer's own projections and indexer.
    pub(crate) fn begin<'ctx>(
        &self,
        c: &'ctx Context<'ctx>,
        w: &mut NativeBatchWorkspace<'ctx>,
        ranges: &[(u64, u64, usize)],
    ) -> Result<()> {
        let side = self.begin_preflight(c, w, ranges)?;
        let g = c.enter().map_err(|e| {
            poison_failed(c, w);
            e
        })?;
        let b = w.blas()?;
        let op = self.enqueue_side(side, b.stream() as *mut c_void, ranges);
        let pop = g.finish();
        if op.is_err() || pop.is_err() {
            poison_failed(c, w)
        }
        combine(op, pop)
    }
    /// The side symbols, once the workspace, the context and the ranges admit a side copy; a still pending one is
    /// waited for.
    fn begin_preflight<'ctx>(
        &self,
        c: &'ctx Context<'ctx>,
        w: &NativeBatchWorkspace<'ctx>,
        ranges: &[(u64, u64, usize)],
    ) -> Result<&Side> {
        let side = self.side.as_ref().ok_or(Error::MissingSymbol("cuStreamCreate"))?;
        w.validate_context(c)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self.pending.get() {
            self.cancel(c)?;
        }
        check_ranges(ranges)?;
        Ok(side)
    }
    /// The side stream and its two events, created on first use (owned by this Transfer, destroyed in Drop).
    fn side_handles(&self, side: &Side) -> Result<(usize, usize, usize)> {
        if let Some(h) = self.handles.get() {
            return Ok(h);
        }
        let (mut s, mut x, mut y) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: fresh out-pointers; CU_STREAM_NON_BLOCKING = 1, CU_EVENT_DISABLE_TIMING = 2; the handles are owned by
        // this Transfer and destroyed in Drop.
        driver_code("cuStreamCreate", unsafe { (side.stream_create)(&mut s, 1) })?;
        driver_code("cuEventCreate", unsafe { (side.event_create)(&mut x, 2) })?;
        driver_code("cuEventCreate", unsafe { (side.event_create)(&mut y, 2) })?;
        let h = (s as usize, x as usize, y as usize);
        self.handles.set(Some(h));
        Ok(h)
    }
    /// Queue the side copy behind the compute stream's work so far and mark it pending.
    fn enqueue_side(&self, side: &Side, compute: *mut c_void, ranges: &[(u64, u64, usize)]) -> Result<()> {
        let (stream, e1, e2) = self.side_handles(side)?;
        // SAFETY: live handles of this context; the compute stream is the workspace's retained stream.
        driver_code("cuEventRecord", unsafe { (side.event_record)(e1 as *mut c_void, compute) })?;
        driver_code("cuStreamWaitEvent", unsafe { (side.stream_wait)(stream as *mut c_void, e1 as *mut c_void, 0) })?;
        // SAFETY: as `copy`: checked extents of live owners; the owners stay leased until `wait_pending` / `cancel` /
        // the chunk's final drain.
        self.enqueue_copies(ranges, stream as *mut c_void)?;
        driver_code("cuEventRecord", unsafe { (side.event_record)(e2 as *mut c_void, stream as *mut c_void) })?;
        self.pending.set(true);
        Ok(())
    }
    /// Enqueue every copy of `ranges` on `stream`.
    fn enqueue_copies(&self, ranges: &[(u64, u64, usize)], stream: *mut c_void) -> Result<()> {
        for (src, dst, n) in ranges {
            // SAFETY: actual checked owner extents, real Context and a live stream;
            // source/destination leases live through the caller's drain or wait.
            driver_code("cuMemcpyAsync", unsafe { (self.copy)(*dst, *src, *n, stream) })?;
        }
        Ok(())
    }
    /// Order the compute stream after the side copy (no host wait). A no-op when nothing is pending.
    pub(crate) fn wait_pending<'ctx>(&self, c: &'ctx Context<'ctx>, w: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        if !self.pending.get() {
            return Ok(());
        }
        let side = self.side.as_ref().ok_or(Error::ContextPoisoned)?;
        let (_, _, e2) = self.handles.get().ok_or(Error::ContextPoisoned)?;
        w.validate_context(c)?;
        let g = c.enter().map_err(|e| {
            w.mark_failed();
            c.poison();
            c.retain_driver();
            e
        })?;
        let b = w.blas()?;
        // SAFETY: live event and the workspace's retained compute stream.
        let code = unsafe { (side.stream_wait)(b.stream() as *mut c_void, e2 as *mut c_void, 0) };
        let pop = g.finish();
        self.pending.set(false);
        if code != 0 || pop.is_err() {
            w.mark_failed();
            c.poison();
            c.retain_driver()
        }
        if code != 0 {
            return Err(Error::Driver { operation: "cuStreamWaitEvent", code });
        }
        pop
    }
    /// Host wait for a pending side copy (an abandoned prefetch: the destination must not be reused or freed under it).
    pub(crate) fn cancel<'ctx>(&self, c: &'ctx Context<'ctx>) -> Result<()> {
        if !self.pending.get() {
            return Ok(());
        }
        let side = self.side.as_ref().ok_or(Error::ContextPoisoned)?;
        let (stream, _, _) = self.handles.get().ok_or(Error::ContextPoisoned)?;
        let g = c.enter().map_err(|e| {
            c.poison();
            c.retain_driver();
            e
        })?;
        // SAFETY: live side stream.
        let code = unsafe { (side.stream_sync)(stream as *mut c_void) };
        let pop = g.finish();
        self.pending.set(false);
        if code != 0 || pop.is_err() {
            c.poison();
            c.retain_driver()
        }
        if code != 0 {
            return Err(Error::Driver { operation: "cuStreamSynchronize", code });
        }
        pop
    }
    pub(crate) fn copy<'ctx>(
        &self,
        c: &'ctx Context<'ctx>,
        w: &mut NativeBatchWorkspace<'ctx>,
        ranges: &[(u64, u64, usize)],
    ) -> Result<()> {
        w.validate_context(c)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        // Private callers derive each address and checked byte extent from actual
        // initialized mapped/device owners; reject overflow and overlap prewrite.
        check_ranges(ranges)?;
        let g = c.enter().map_err(|e| {
            poison_failed(c, w);
            e
        })?;
        let b = w.blas()?;
        let op = c.driver.api.synchronize().and_then(|()| self.enqueue_copies(ranges, b.stream() as *mut c_void));
        let sync = b.synchronize();
        let pop = g.finish();
        if op.is_err() || sync.is_err() || pop.is_err() {
            poison_failed(c, w)
        }
        combine(combine(op, sync), pop)
    }
    /// `copy` for a caller that has already fenced every writer of the sources (a completed verifier commit event):
    /// the same stream-ordered copies and drain, without the context-wide synchronize first.
    pub(crate) fn copy_fenced<'ctx>(
        &self,
        c: &'ctx Context<'ctx>,
        w: &mut NativeBatchWorkspace<'ctx>,
        ranges: &[(u64, u64, usize)],
    ) -> Result<()> {
        w.validate_context(c)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        check_ranges(ranges)?;
        let g = c.enter().map_err(|e| {
            poison_failed(c, w);
            e
        })?;
        let b = w.blas()?;
        // The caller's fence replaces the context synchronize.
        let op = self.enqueue_copies(ranges, b.stream() as *mut c_void);
        let sync = b.synchronize();
        let pop = g.finish();
        if op.is_err() || sync.is_err() || pop.is_err() {
            poison_failed(c, w)
        }
        combine(combine(op, sync), pop)
    }
}
// SAFETY (Drop): `copy` is never called after drop; libcuda itself stays loaded (the driver holds its own reference),
// and every `Transfer::copy*` drains its stream before returning, so no enqueued copy outlives the dlclose.
impl Drop for Transfer {
    fn drop(&mut self) {
        // the side copy is waited for by `cancel` before a context goes away; here only the handles are
        // released (errors ignored)
        if let (Some(side), Some((s, x, y))) = (self.side.as_ref(), self.handles.get()) {
            unsafe {
                (side.stream_sync)(s as *mut c_void);
                (side.event_destroy)(x as *mut c_void);
                (side.event_destroy)(y as *mut c_void);
                (side.stream_destroy)(s as *mut c_void);
            }
        }
        if !self.library.is_null() {
            unsafe { libc::dlclose(self.library) };
            self.library = std::ptr::null_mut();
        }
    }
}
