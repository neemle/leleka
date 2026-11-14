//! The optional batch-copy entry of `AsyncApi` (the lent-slot refill's `LELEKA_REFILL_BATCH`): resolved only when the
//! driver exports both symbols; a missing one leaves the per-copy path.
use super::{AsyncApi, Error, Event, Library, Result, Stream, c_int, c_uint, c_void, check};
use crate::refill_batch_copy::BatchCall;

/// `cuMemcpyBatchAsync_v2` (CUDA 12.8+/13, the form without `failIdx`): dsts, srcs, sizes, count, attrs, attrsIdxs,
/// numAttrs, stream. The same prototype as `original_gpu_schedule_ffi::platform::CopyBatch`.
type CopyBatch = unsafe extern "C" fn(
    *mut u64,
    *mut u64,
    *mut usize,
    usize,
    *mut BatchAttributes,
    *mut usize,
    usize,
    *mut c_void,
) -> c_int;
/// `cuStreamWaitEvent`: stream, event, flags.
type WaitEvent = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;

/// `CUmemcpyAttributes`: srcAccessOrder, srcLocHint {type, id}, dstLocHint {type, id}, flags (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchAttributes {
    src_access_order: u32,
    src_loc: [i32; 2],
    dst_loc: [i32; 2],
    flags: u32,
}
const _: () = assert!(std::mem::size_of::<BatchAttributes>() == 24);
/// `CU_MEMCPY_SRC_ACCESS_ORDER_STREAM`: the source is read in stream order (the bank stays retained to the fence).
const SRC_ACCESS_ORDER_STREAM: u32 = 1;

pub(crate) struct BatchCopyApi {
    copy: CopyBatch,
    wait_event: WaitEvent,
}

impl BatchCopyApi {
    pub(super) fn resolve(library: &Library) -> Option<Self> {
        // SAFETY: fixed C names and a live dlopen owner; a null address maps to `None`.
        let copy = unsafe { libc::dlsym(library.0, c"cuMemcpyBatchAsync_v2".as_ptr()) };
        // SAFETY: as above.
        let wait = unsafe { libc::dlsym(library.0, c"cuStreamWaitEvent".as_ptr()) };
        if copy.is_null() || wait.is_null() {
            return None;
        }
        // SAFETY: non-null addresses of the named symbols; `CopyBatch` and `WaitEvent` are their exact C signatures.
        Some(unsafe {
            Self {
                copy: std::mem::transmute::<*mut c_void, CopyBatch>(copy),
                wait_event: std::mem::transmute::<*mut c_void, WaitEvent>(wait),
            }
        })
    }
}

impl AsyncApi {
    /// Whether the driver exports the batch-copy entry (and `cuStreamWaitEvent`).
    pub(crate) fn can_batch(&self) -> bool {
        self.batch.is_some()
    }
    /// One `cuMemcpyBatchAsync_v2` of `call` on `stream` (never the legacy default stream: the caller passes a
    /// created stream). The descriptor arrays are consumed during the call; the sources and destinations must stay
    /// alive until the stream's fence.
    pub(crate) fn copy_batch(&self, call: &mut BatchCall, stream: Stream) -> Result<()> {
        let batch = self.batch.as_ref().ok_or(Error::MissingSymbol("cuMemcpyBatchAsync_v2"))?;
        let count = call.sizes.len();
        if count == 0 {
            return Ok(());
        }
        if call.destinations.len() != count || call.sources.len() != count || stream.0 == 0 {
            return Err(Error::InvalidSize);
        }
        let mut attributes =
            BatchAttributes { src_access_order: SRC_ACCESS_ORDER_STREAM, src_loc: [0, 0], dst_loc: [0, 0], flags: 0 };
        let mut index = 0usize;
        // SAFETY: the three arrays hold `count` entries each (checked above) and, with `attributes`/`index`, live
        // across the call; the driver copies the descriptors during it. Every source is a slice of a bank the caller
        // retains until the stream's fence (srcAccessOrder STREAM); every destination is a validated slot subspan.
        check("cuMemcpyBatchAsync_v2", unsafe {
            (batch.copy)(
                call.destinations.as_mut_ptr(),
                call.sources.as_mut_ptr(),
                call.sizes.as_mut_ptr(),
                count,
                &mut attributes,
                &mut index,
                1,
                stream.0 as *mut c_void,
            )
        })
    }
    /// `cuStreamWaitEvent(stream, event, 0)`: later work of `stream` waits for the event's recorded work.
    pub(crate) fn wait_event(&self, stream: Stream, event: Event) -> Result<()> {
        let batch = self.batch.as_ref().ok_or(Error::MissingSymbol("cuStreamWaitEvent"))?;
        // SAFETY: live owned handles in their actual current Context; no host memory is passed.
        check("cuStreamWaitEvent", unsafe { (batch.wait_event)(stream.0 as *mut c_void, event.0 as *mut c_void, 0) })
    }
}
