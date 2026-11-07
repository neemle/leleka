//! prefill.cpp `Stager` (166..294): the prompt path's host staging of experts that are not page-locked. Helper
//! threads copy each such expert's gate/up/down bytes, in launch order, into a ring of page-locked host buffers
//! ahead of the launches; the launching thread DMAs a buffer once its copy is ready, and the buffer is free again
//! once that DMA has completed. Copied in line by the launching thread (a pageable `cuMemcpyHtoDAsync`, which the
//! driver stages and which faults a mapped file in on one thread), the GPU waited for every copy.
//!
//! The helpers also check every block scale of the bytes they copied finite (the routed formats' one FP16 field,
//! see `encoded_finite` of the runtime): a staged expert is admitted there instead of by a separate host pass
//! over the source, so the source is read once.
//!
//! The helpers never call CUDA: the launching thread records the DMA events and releases the buffers. Every job
//! pointer is into a bank the copy ring retains, and `finish` (run before the ring releases the bank, on every
//! path) returns only once no helper is copying.
// Raw page-locked buffers shared with the helper threads (see the SAFETY notes).
#![allow(unsafe_code)]
use crate::{Error, Result, api};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Jobs of one layer at most (every routed expert).
const MAX_JOBS: usize = 512;

/// One expert's three role slices (address, length, raw GGUF kind), copied back to back into one buffer.
#[derive(Clone, Copy)]
pub(super) struct Job {
    pub(super) pieces: [(usize, usize, u32); 3],
    /// Memory priority the helper reads these pages at (Windows; 0: leave the thread's default): see `layer_priority`.
    pub(super) priority: u8,
}

/// The default memory priority of a thread on Windows.
const NORMAL_PRIORITY: u8 = 5;
/// The priority of the layers whose experts are not meant to stay cached.
const LOW_PRIORITY: u8 = 1;
const LAYERS: usize = 48;

struct Wake {
    generation: u32,
    jobs: Arc<[Job]>,
    quit: bool,
}
struct Shared {
    wake: Mutex<Wake>,
    cv: Condvar,
    /// generation << 32 | job count << 16 | next job to claim
    head: AtomicU64,
    /// the generation in which job j's buffer was filled (finite) / found non-finite (high bit)
    ready: Box<[AtomicU32]>,
    /// jobs below this have their buffers free again (their DMA completed)
    released: AtomicUsize,
    active: AtomicUsize,
    buffers: Box<[usize]>,
    buffer_bytes: usize,
}
const NON_FINITE: u32 = 1 << 31;

/// The page-locked ring and its helper threads, persistent across layers and chunks (one per copy schedule).
pub(super) struct HostStage {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// page-aligned allocations backing `shared.buffers`, page-locked while `registered`
    allocations: Vec<(*mut u8, std::alloc::Layout)>,
    registered: Vec<usize>,
    api: Option<api::MappedApi>,
    generation: u32,
    jobs: usize,
    /// bytes job `j`'s helper copies into its buffer (sum of its pieces): all `wait` may hand out
    sizes: Vec<usize>,
    issued: usize,
    poisoned: bool,
    /// `LELEKA_STAGE_VERIFY` (bring-up): the layer's jobs, kept to compare each buffer with its source before the
    /// buffer is released
    job_list: Option<Arc<[Job]>>,
    verified: usize,
}

#[cfg(test)]
#[path = "mmq_original_host_stage/tests.rs"]
mod tests;

#[path = "mmq_original_host_stage/verify_enabled_fn.rs"]
mod verify_enabled_fn;
#[allow(unused_imports)]
use verify_enabled_fn::apply_priority;
#[allow(unused_imports)]
use verify_enabled_fn::block_bytes;
#[allow(unused_imports)]
pub(super) use verify_enabled_fn::layer_priority;
#[allow(unused_imports)]
pub(super) use verify_enabled_fn::scales_finite;
#[allow(unused_imports)]
use verify_enabled_fn::verify_enabled;
#[path = "mmq_original_host_stage/impl_hoststage.rs"]
mod impl_hoststage;
