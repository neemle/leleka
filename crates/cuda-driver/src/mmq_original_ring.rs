//! Literal Original ordinary-walk copy ring, prefill.cpp1693–1830. The actual
//! arena row loan, registered source bank and all stable ABI owners outlive work.
use super::{Context, DeviceBuffer, Error, FORMATS, GroupArena, MmqFormat, Result, TMP, combine, ffi, kind};
use crate::ffi::original_enqueue::{Api, Command};
use crate::original_gpu_schedule::{OriginalEventKind, OriginalGpuEvent, OriginalGpuStream, OriginalStreamKind};
use leleka_model_format::qwen4exp::{ResidentExpertBankSpan, TensorRole};
use std::rc::Rc;
#[path = "mmq_original_host_stage.rs"]
mod host_stage;
use host_stage::{HostStage, Job};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "mmq_original_chunk_stream.rs"]
mod chunk_stream;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use chunk_stream::prefetch_point;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use chunk_stream::{ChunkStream, Entry as StreamEntry};
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
struct ChunkStream;
const COMMAND_CAP: usize = 2048;
/// The experts one layer streams through the copy ring: the layer, the registered bank, the three formats and the
/// per-expert bank spans.
pub struct RingExperts<'read, 'ctx> {
    pub layer: usize,
    pub bank: Rc<crate::MappedExpertBank<'ctx>>,
    pub formats: [MmqFormat; 3],
    pub sources: &'read [[ResidentExpertBankSpan; 3]],
}
/// The destinations of one gather: the gate/up weight slot and the down weight slot.
#[derive(Clone, Copy)]
pub(crate) struct GatherDest {
    pub(crate) gate_up: ffi::BufferHandle,
    pub(crate) down_out: ffi::BufferHandle,
}
trait RingArena: GroupArena {
    fn stage_slots(&self) -> Result<usize>;
    fn stage_span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)>;
    fn cache_span(&self, layer: usize, expert: usize) -> Result<Option<(ffi::BufferHandle, usize)>>;
    fn matches_context(&self, c: &Context<'_>) -> bool;
}
struct Slot {
    span: ffi::BufferHandle,
    bytes: usize,
    /// filled / read / held for a prefetched source until its gather (`LELEKA_PREFILL_RING_PREFETCH`)
    state: crate::ring_prefetch::SlotState,
}
struct Events<'ctx> {
    copied: Option<OriginalGpuEvent<'ctx>>,
    used: Option<OriginalGpuEvent<'ctx>>,
}
/// EXPERIMENTAL diagnostic (STRA-235): drain the copy stream after every expert DMA (`Copies`) and / or the compute
/// stream after every queued MMQ command (`Commands`) of the prompt copy ring: less overlap between copies, kernels and
/// the host's lookahead. `LELEKA_RING_SERIALIZE=1` switches both on; so does the existence of the file named by
/// `LELEKA_RING_SERIALIZE_FILE`; the files named by `LELEKA_RING_SERIALIZE_COPY_FILE` /
/// `LELEKA_RING_SERIALIZE_CMD_FILE` switch one side each. The files are looked at most every 250 ms, so an A/B can
/// switch arms inside one engine. Same work, same order; slower. Off by default.
#[derive(Clone, Copy)]
enum Drain {
    Copies,
    Commands,
}

/// Persistent Original Prefill copy/compute streams and copied/used event arrays.
/// The caller supplies the actual physical arena's ring count, not a guessed
/// device/queue capacity. Its exclusive borrow spans every whole layer drain.
pub struct OriginalMmqCopySchedule<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Rc<Api>>,
    copy: Option<OriginalGpuStream<'ctx>>,
    compute: Option<OriginalGpuStream<'ctx>>,
    events: Vec<Events<'ctx>>,
    failed: bool,
    closed: bool,
    host_metadata_outside: usize,
    /// prefill.cpp's `Stager` for experts that are not page-locked (a pageable, file-mapped bank): created on
    /// first use, with one completion event per page-locked buffer.
    host: Option<HostStage>,
    host_events: Vec<OriginalGpuEvent<'ctx>>,
    /// prefill.cpp's `stream_all` issuer for the current prompt chunk (`begin_prompt_stream`), its bank and
    /// raw per-slot events.
    stream: Option<ChunkStream>,
    stream_bank: Option<Rc<crate::MappedExpertBank<'ctx>>>,
    stream_events: Vec<usize>,
    stream_started: Option<std::time::Instant>,
    /// The per-layer status words, kept between layers: a cuMemFree per layer would synchronize the whole device
    /// (the copy stream included) and wait for every queued expert copy. `(bytes, buffer)`.
    status_pool: Option<(usize, DeviceBuffer<'ctx>)>,
    /// EXPERIMENTAL ring prefetch (`LELEKA_PREFILL_RING_PREFETCH`, off by default): the policy, the per-layer miss
    /// history and the experts copied ahead for the next layer's ring.
    prefetch: RingPrefetch<'ctx>,
}
struct Source<'read> {
    spans: &'read [ResidentExpertBankSpan; 3],
    resident: Option<[ffi::BufferHandle; 3]>,
    slot: Option<usize>,
    /// the host staging job of an expert copied through `HostStage`
    job: Option<usize>,
    /// the chunk stream entry of an expert the issuer copies (`begin_prompt_stream`)
    entry: Option<usize>,
    /// slot offsets of gate, up and down after a page-aligned copy (claude/ledger); `None`: the literal blob layout 0,
    /// gu, 2*gu
    dest: Option<[usize; 3]>,
    /// the expert was prefetched into `slot` before the router ran: no stage copy
    prefetched: bool,
}
/// Private owner: no external pointer/ready event can manufacture a stage.
/// The actual source Rc prevents unregister/free during H2D or gathered use.
pub(super) struct Ring<'read, 'ctx> {
    context: &'ctx Context<'ctx>,
    read: &'read dyn RingArena,
    bank: Option<Rc<crate::MappedExpertBank<'ctx>>>,
    schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
    slots: Vec<Slot>,
    sources: Vec<Source<'read>>,
    commands: Vec<Command>,
    status: Option<DeviceBuffer<'ctx>>,
    flags: Vec<u8>,
    stage_next: usize,
    /// host staging started for this layer; DMAs of staged jobs known complete (in order)
    staging: bool,
    /// this layer's experts come from the chunk stream
    streamed: bool,
    layer: u8,
    stage_done: usize,
    /// slots still reserved for a prefetched expert (0 without the prefetch: the literal ring)
    reserved: usize,
    submitted: bool,
    drained: bool,
    closed: bool,
}

#[path = "mmq_original_ring/skip_expert_dma.rs"]
mod skip_expert_dma;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[allow(unused_imports)]
pub(crate) use skip_expert_dma::prefetch_point;
#[allow(unused_imports)]
use skip_expert_dma::serialize_ring;
#[allow(unused_imports)]
use skip_expert_dma::skip_expert_dma;
#[path = "mmq_original_ring/original_mmq_copy_schedule.rs"]
mod original_mmq_copy_schedule;
#[path = "mmq_original_ring/original_mmq_copy_schedule_drop.rs"]
mod original_mmq_copy_schedule_drop;
#[path = "mmq_original_ring/ring.rs"]
mod ring;
#[path = "mmq_original_ring/ring_drop.rs"]
mod ring_drop;
#[path = "mmq_original_ring/ring_prefetch_issue.rs"]
mod ring_prefetch_issue;
use ring_prefetch_issue::RingPrefetch;
pub use ring_prefetch_issue::{PrefetchSource, PrefetchTarget};
