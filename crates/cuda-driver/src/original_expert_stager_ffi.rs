//! Audited child of ffi. Only the closed Stager creates these address records.
//! Actors retain real immutable bank spans, host buffers and destination owners
//! until worker join AND DMA drain. No Context/Rc/session crosses a thread.
use super::{BufferHandle, ContextHandle};
use crate::{Error, Result};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
type HostAlloc = unsafe extern "C" fn(*mut Handle, usize, u32) -> i32;
type HandleCall = unsafe extern "C" fn(Handle) -> i32;
type EventCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
type EventRecord = unsafe extern "C" fn(Handle, Handle) -> i32;
type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> i32;
type Copy = unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> i32;
type Pop = unsafe extern "C" fn(*mut Handle) -> i32;
type Elapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> i32;
// usize is the real dlopen handle, not a CUDA owner. This auto-Send/Sync table
// holds only immutable C ABI function pointers; there is no unsafe Send impl.
pub(crate) struct Api {
    library: usize,
    host_alloc: HostAlloc,
    host_free: HandleCall,
    event_create: EventCreate,
    event_destroy: HandleCall,
    event_sync: HandleCall,
    event_query: HandleCall,
    event_record: EventRecord,
    stream_wait: StreamWait,
    copy: Copy,
    push: HandleCall,
    pop: Pop,
    event_elapsed: Elapsed,
}
// Actual fallback allocation remains on the actor. Workers receive only this
// allocation's checked address, never a Vec/Rc or thread-confined CUDA owner.
pub(crate) struct HostBuffer {
    address: usize,
    bytes: usize,
    pinned: bool,
    pageable: Option<Vec<u8>>,
}
#[derive(Clone, Copy)]
pub(crate) struct WorkerSlot {
    address: usize,
    bytes: usize,
    pub(crate) event: usize,
}
/// A stream handle and the event recorded on it right after the copy it carries.
#[derive(Clone, Copy)]
pub(crate) struct StreamEvent {
    pub(crate) stream: usize,
    pub(crate) event: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct CopyJob {
    source: [(usize, usize); 3],
    bytes: usize,
}

pub(crate) struct ExpertFileMap {
    address: usize,
    bytes: usize,
}

#[cfg(test)]
#[path = "original_expert_stager_ffi/tests.rs"]
mod tests;

#[path = "original_expert_stager_ffi/check_fn.rs"]
mod check_fn;
#[allow(unused_imports)]
use check_fn::check;
#[path = "original_expert_stager_ffi/impl_api.rs"]
mod impl_api;
#[path = "original_expert_stager_ffi/impl_hostbuffer.rs"]
mod impl_hostbuffer;
