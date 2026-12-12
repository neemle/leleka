//! Literal prefill.cpp1159..1286/1830..1854 stream_all. All nonresident
//! experts, even unused ones, advance in layer/expert order. This actor is
//! private to a synchronous scope: a caller cannot forget an asynchronous
//! guard and reuse/free the borrowed actual arena while its issuer is running.
use super::{
    Arc, AtomicBool, AtomicUsize, Error, HEADROOM, JoinHandle, MAX_JOBS, META_CAP, Mutex, Ordering,
    OriginalExpertStager, OriginalGpuStream, Result, SOURCE_CAP, Shared, Source, WORKER_STACK, abi, available_memory,
    combine, size_of, thread,
};
use crate::{OriginalPromptRows, ffi::BufferHandle};
const GPU_RING_MAX: usize = 512;
/// Entries of the per-layer first-job table: one per layer of the largest compiled model, and one past the last.
const LAYER_STARTS: usize = leleka_model_profile::MAX_LAYERS as usize + 1;
#[derive(Clone, Copy)]
pub struct OriginalStreamAllOptions {
    pub minimum_rows: usize,
    pub issuer: bool,
}
/// The copy stream that moves expert blobs and the compute stream that consumes them in one stream-all pass.
pub struct OriginalStreamPair<'ctx> {
    pub copy: OriginalGpuStream<'ctx>,
    pub compute: OriginalGpuStream<'ctx>,
}
/// The layers `first..end` a stream-all pass covers, its options and the host bytes it may use.
#[derive(Clone, Copy)]
pub struct OriginalStreamAllPass {
    pub first: u8,
    pub end: u8,
    pub options: OriginalStreamAllOptions,
    pub host_allowance: usize,
}
#[derive(Clone, Copy)]
struct Entry {
    layer: u8,
    expert: u32,
    bytes: usize,
    job: usize,
}
pub(super) struct EventBank {
    copied: Vec<usize>,
    used: Vec<usize>,
    live: Vec<AtomicBool>,
}
struct Issuer {
    entries: Vec<Entry>,
    targets: Vec<BufferHandle>,
    events: Arc<EventBank>,
    issued: AtomicUsize,
    consumed: AtomicUsize,
    stop: AtomicBool,
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
    ring: usize,
}
/// Only borrowed by run_stream_all's consumer; no standalone constructor,
/// owned pending result or arbitrary pointer method. GPU producer callbacks
/// are crate-private and consume checked actual cache/arena handles.
pub struct OriginalStreamAll<'s, 'arena, 'loan, 'ctx> {
    stager: &'s mut OriginalExpertStager<'ctx>,
    rows: Option<OriginalPromptRows<'arena, 'loan, 'ctx>>,
    copy: Option<OriginalGpuStream<'ctx>>,
    compute: Option<OriginalGpuStream<'ctx>>,
    issuer: Arc<Issuer>,
    thread: Option<JoinHandle<()>>,
    layer_start: [usize; LAYER_STARTS],
    /// Routed experts of every layer of the pass; the stream carries or finds each of them, in ascending order.
    experts: usize,
    first: u8,
    end: u8,
    next_layer: u8,
    cursor: usize,
    finished: bool,
}
pub struct OriginalStreamAllCompleted<'arena, 'loan, 'ctx> {
    rows: OriginalPromptRows<'arena, 'loan, 'ctx>,
    copy: OriginalGpuStream<'ctx>,
    compute: OriginalGpuStream<'ctx>,
    streamed: usize,
}

// Closed whole-forward consumer. The original issuer implementation above is
// unchanged; only actual Rows ownership leaves its internal scope temporarily.
// This scope is borrowed synchronously and has no pending/extract operation.
pub struct OriginalStreamAllForward<'f, 's, 'arena, 'loan, 'ctx> {
    scope: &'f mut OriginalStreamAll<'s, 'arena, 'loan, 'ctx>,
    lease: crate::OriginalPromptLeaseIdentity,
    rows: usize,
    resident: Vec<Option<(BufferHandle, usize)>>,
}

// Original1751..1784: each blob's LAST read is its gather into real
// persistent grp_gu/grp_d. Release that ring slot immediately after gather,
// NOT after collecting raw pointers or waiting for all sparse group members.
const ORIGINAL_MMQ_GROUP: usize = 16;
/// Private callback loan from a current real cache prefix or copied Stage slot.
/// This transport view certifies no format, binding, finite or session state.
pub(crate) struct OriginalStreamAllMember<'member, 'ctx> {
    context: &'ctx crate::Context<'ctx>,
    expert: u32,
    blob: BufferHandle,
    bytes: usize,
    _borrow: std::marker::PhantomData<&'member ()>,
}
/// The actual members whose gathers returned, not their already released Stage
/// pointers. Root's producer owns the real persistent copied MMQ bank throughout.
pub(crate) struct OriginalStreamAllGatheredGroup<'group> {
    first: usize,
    experts: &'group [u32],
}
/// Closed driver producer implemented only by the actual MMQ layer adapter.
/// gather MUST enqueue its final blob read into its real grp_gu/grp_d slot
/// before returning. project owns those copied destinations and enqueues actual
/// grouped GU/SwiGLU/Q8/Down/scatter on the SAME compute stream. A success return
/// is scheduling progress only; numerical/current-row guards stay with producer.
pub(crate) trait OriginalStreamAllGroupProducer<'ctx> {
    fn validate(
        &self,
        context: &crate::Context<'ctx>,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        layer: u8,
    ) -> Result<()>;
    fn gather(
        &mut self,
        member: &OriginalStreamAllMember<'_, 'ctx>,
        group_slot: usize,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()>;
    fn project(
        &mut self,
        group: &OriginalStreamAllGatheredGroup<'_>,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()>;
}

mod original_stream_all_options;
mod original_expert_stager;
