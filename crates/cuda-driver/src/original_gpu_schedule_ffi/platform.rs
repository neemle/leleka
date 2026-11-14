//! Defines `Handle`, `Library`, `StreamCreate` and 21 more.
//! Split out of `abi` to keep its files under the line limit.

use super::{Error, Result};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
struct Library(Handle);
type StreamCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
type StreamCall = unsafe extern "C" fn(Handle) -> i32;
type StreamPriority = unsafe extern "C" fn(Handle, *mut i32) -> i32;
type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> i32;
type EventCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
type EventCall = unsafe extern "C" fn(Handle) -> i32;
type EventRecord = unsafe extern "C" fn(Handle, Handle) -> i32;
type EventElapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> i32;
type Begin = unsafe extern "C" fn(Handle, u32) -> i32;
type End = unsafe extern "C" fn(Handle, *mut Handle) -> i32;
type Nodes = unsafe extern "C" fn(Handle, *mut Handle, *mut usize) -> i32;
type Instantiate = unsafe extern "C" fn(*mut Handle, Handle, u64) -> i32;
type GraphCall = unsafe extern "C" fn(Handle) -> i32;
type GraphStream = unsafe extern "C" fn(Handle, Handle) -> i32;
type CopyH2d = unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> i32;
type HostFn = unsafe extern "C" fn(*mut c_void);
/// `cuMemcpyBatchAsync_v2` (CUDA 12.8+/13): dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream.
type CopyBatch =
    unsafe extern "C" fn(*mut u64, *mut u64, *mut usize, usize, *mut BatchAttributes, *mut usize, usize, Handle) -> i32;
/// `cuStreamWriteValue32_v2`: stream, device address, value, flags.
type WriteValue = unsafe extern "C" fn(Handle, u64, u32, u32) -> i32;
/// `CUmemcpyAttributes`: srcAccessOrder, srcLocHint {type, id}, dstLocHint {type, id}, flags.
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchAttributes {
    src_access_order: u32,
    src_loc: [i32; 2],
    dst_loc: [i32; 2],
    flags: u32,
}
type LaunchHostFn = unsafe extern "C" fn(Handle, HostFn, *mut c_void) -> i32;
/// One `fetch_dma` flag raise: the mapped host word and the ring value it must reach.
struct Raise {
    word: usize,
    value: u32,
}
pub(crate) struct Api {
    _library: Library,
    create: StreamCreate,
    destroy: StreamCall,
    sync: StreamCall,
    query: StreamCall,
    priority: StreamPriority,
    wait: StreamWait,
    event_create: EventCreate,
    event_destroy: EventCall,
    event_record: EventRecord,
    event_query: EventCall,
    event_sync: EventCall,
    elapsed: EventElapsed,
    begin: Begin,
    end: End,
    nodes: Nodes,
    instantiate: Instantiate,
    graph_destroy: GraphCall,
    exec_destroy: GraphCall,
    upload: GraphStream,
    launch: GraphStream,
    copy_h2d: CopyH2d,
    host_fn: LaunchHostFn,
    copy_batch: Option<CopyBatch>,
    write_value: Option<WriteValue>,
    /// set when the driver refused the batch / stream-write call once (WSL, older drivers): the plain calls take over
    batch_refused: std::sync::atomic::AtomicBool,
    write_refused: std::sync::atomic::AtomicBool,
}

#[path = "platform/library_drop.rs"]
mod library_drop;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use library_drop::callback_warmup_enabled;
#[allow(unused_imports)]
use library_drop::check;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use library_drop::noop_host_fn;
#[allow(unused_imports)]
use library_drop::raise_after_copies;
#[path = "platform/api.rs"]
mod api;
#[path = "platform/async_copies_and_flag_writes.rs"]
mod async_copies_and_flag_writes;
