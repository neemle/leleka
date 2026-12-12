//! Literal Original prefill.cpp166..294 durable-source Stager. The actor owns
//! the genuine source directory and every asynchronous destination until drain.
//! This is byte transport only, never finite/current-row/expert-hit authority.
use crate::ffi::original_stager as abi;
use crate::{Context, DeviceBuffer, Error, OriginalGpuStream, Result, combine};
use leleka_model_format::qwen4exp::{
    FileExpertSourceLease, LayerRole, ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertBankSpan,
    TensorRole,
};
use std::{
    io::Read,
    mem::size_of,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};
use leleka_model_profile::{MAX_EXPERTS, MAX_LAYERS};
/// Expert jobs of one window: every expert of every layer of the largest compiled model.
const MAX_JOBS: usize = MAX_LAYERS as usize * MAX_EXPERTS as usize;
const WORKER_STACK: usize = 8 * 1024 * 1024;
const HEADROOM: usize = 8 * 1024 * 1024 * 1024;
const SOURCE_CAP: u64 = 52 * 1024 * 1024 * 1024;
const META_CAP: usize = 16 * 1024 * 1024;
/// Literal host ring/thread defaults. These options do not select stream_all.
#[derive(Clone, Copy, Debug, Default)]
pub struct OriginalStagerOptions {
    pub ring_override: Option<i32>,
    pub thread_override: Option<i32>,
}
/// Genuine complete expert G/U/D extents, in Original blob concatenation order.
/// Each opaque span is checked against the retained admitted 144-bank directory.
pub struct OriginalStagerJob {
    spans: Option<[ResidentExpertBankSpan; 3]>,
    file: Option<(u8, u32)>,
}
struct FileSource {
    lease: std::rc::Rc<FileExpertSourceLease>,
    map: abi::ExpertFileMap,
}
struct Source {
    lease: Option<ResidentExpertBankLease>,
    members: Vec<ResidentExpertBankMember>,
    file: Option<FileSource>,
}
struct Work {
    generation: u32,
    quit: bool,
    jobs: Vec<abi::CopyJob>,
}
struct Shared {
    work: Mutex<Work>,
    cv: Condvar,
    head: AtomicU64,
    issued: AtomicUsize,
    active: AtomicUsize,
    ready: Vec<AtomicU8>,
    started: AtomicUsize,
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
    slots: Vec<abi::WorkerSlot>,
}
struct Active<'a>(&'a Shared);
struct Slot {
    buffer: abi::HostBuffer,
    event: usize,
}
struct Flight<'ctx> {
    jobs: Vec<OriginalStagerJob>,
    destinations: Vec<DeviceBuffer<'ctx>>,
    stream: OriginalGpuStream<'ctx>,
    next: usize,
    drained: bool,
}
/// Not Send: actual Context and Rc bank owners never leave the actor. Workers
/// retain only the private immutable ABI table and validated integer addresses.
pub struct OriginalExpertStager<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Arc<abi::Api>,
    source: Option<Source>,
    slots: Vec<Slot>,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    flight: Option<Flight<'ctx>>,
    generation: u32,
    blob_bytes: usize,
    host_bytes: usize,
    metadata_bytes: usize,
    closed: bool,
    external: bool,
    stream_events: Option<Arc<stream_all::EventBank>>,
}
pub struct OriginalStagerBatch<'batch, 'ctx> {
    stager: &'batch mut OriginalExpertStager<'ctx>,
    finished: bool,
}
/// Actual worker quiescence + stream completion observed. Still no model/finite
/// authority; old numeric/source/current-txn checks remain with the consumer.
pub struct OriginalStagerCompleted<'ctx> {
    destinations: Vec<DeviceBuffer<'ctx>>,
    stream: OriginalGpuStream<'ctx>,
}

mod stream_all;
pub use stream_all::{
    OriginalStreamAll, OriginalStreamAllCompleted, OriginalStreamAllForward, OriginalStreamAllOptions,
};
pub(crate) use stream_all::{OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember};

/// Source-owned actual contiguous G/U/D assembly, never a finite/pinned or
/// current-row certificate. The source FD and genuine Context remain retained
/// alongside initialized host storage until the closed cache fill drains.
pub struct OriginalFileExpertBlob<'ctx> {
    context: &'ctx Context<'ctx>,
    source: std::rc::Rc<FileExpertSourceLease>,
    layer: u8,
    expert: u32,
    bytes: Box<[u8]>,
}

#[cfg(test)]
mod tests;

mod original_stager_options;
mod stager_workers;
#[cfg(windows)]
use stager_workers::available_memory;
#[cfg(unix)]
use stager_workers::available_memory;
use stager_workers::metadata;
use stager_workers::worker;
mod context;
mod original_expert_stager_lifecycle;
mod original_stager_batch;
