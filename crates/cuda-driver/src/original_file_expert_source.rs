//! Original FileExpertSource Linux GGUF path: compact contiguous expert G/U/D
//! RAM complement, real mapped pin predicate, age cache, prefetch and warm.
//! Bytes are transport source, never finite/model-row/CPU/GPU-hit certificates.
use crate::ffi::{original_file_source as abi, original_stager::ExpertFileMap};
use crate::{Context, Error, OriginalExpertCache, Result, combine};
use leleka_model_format::qwen4exp::{FileExpertSourceLease, LayerRole};
use std::{
    cell::Cell,
    collections::HashMap,
    mem::size_of,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::Instant,
};
/// Capacities of the per-expert tables: the layers and experts of the largest compiled model. A source uses the
/// first `layers` layers and `experts` experts of its own lease; the flat key of an expert is `layer * EXPERTS +
/// expert` whatever the model.
const LAYERS: usize = leleka_model_profile::MAX_LAYERS as usize;
const EXPERTS: usize = leleka_model_profile::MAX_EXPERTS as usize;
const N: usize = LAYERS * EXPERTS;
const NONE: usize = usize::MAX;
const GIB: usize = 1 << 30;
const SOURCE_CAP: usize = 52 * GIB;
const META_CAP: usize = 16 << 20;
#[derive(Clone, Copy)]
pub struct OriginalResidentOptions {
    pub pin: bool,
    pub headroom_bytes: usize,
    pub budget_bytes: u64,
    pub lend_from_slot: Option<usize>,
    pub partial_pin: bool,
    pub partial_pin_cap: usize,
}
struct Stage {
    data: Box<[u8]>,
    key: usize,
    epoch: u64,
    used: u64,
    busy: bool,
}
#[derive(Default, Clone, Copy)]
pub struct OriginalFileSourceCounters {
    pub reads: u64,
    pub ram_reads: u64,
    pub file_reads: u64,
    pub file_read_bytes: u64,
    pub file_blob_bytes: u64,
    pub file_us: u64,
    pub warm_hits: u64,
    pub warmed: u64,
    pub exchanges: u64,
}
struct Exchange {
    incoming: usize,
    outgoing: usize,
    q: usize,
    bytes: usize,
}
pub struct OriginalFileExpertSource<'ctx> {
    context: &'ctx Context<'ctx>,
    lease: Rc<FileExpertSourceLease>,
    map: Option<ExpertFileMap>,
    api: Option<Arc<abi::Api>>,
    layer_bytes: [usize; LAYERS],
    /// Trunk layers with routed experts, and routed experts per layer, of the lease.
    layers: usize,
    experts: usize,
    maximum: usize,
    arena: Option<abi::Arena>,
    offsets: Vec<usize>,
    ready: bool,
    lent_slots: usize,
    stage: Vec<Stage>,
    stage_of: HashMap<usize, usize>,
    seq: u64,
    epoch: u64,
    last_layer: Option<usize>,
    warm_stamp: Vec<u32>,
    fetch_threads: usize,
    exchange: Option<abi::Arena>,
    exchange_capacity: usize,
    staged: Vec<Exchange>,
    overrides: Vec<usize>,
    counts: Cell<OriginalFileSourceCounters>,
    closed: bool,
    failed: bool,
}
/// Borrowed initialized actual source; affine parent lifetime must enclose every
/// copy/CPU consumer and its completion. Private alias is available only when
/// this entire actual expert falls in a successfully mapped registered range.
pub struct OriginalFileSourceBlob<'source, 'ctx> {
    source: &'source OriginalFileExpertSource<'ctx>,
    layer: usize,
    expert: usize,
    bytes: &'source [u8],
    alias: Option<u64>,
}

#[derive(Clone, Copy)]
pub struct OriginalSourceSwap {
    pub layer: usize,
    pub incoming: usize,
    pub outgoing: usize,
}

/// Genuine prefill source classification. Transient GGUF roles assemble in the
/// Stager ring, unpinned durable complement copies once into that ring, and a
/// wholly registered complement skips that host copy and issues one direct H2D.
/// The actor must retain this actual borrow until issuer+workers+DMA drain.
pub(crate) enum OriginalFileStreamSource<'source, 'ctx> {
    Pinned(OriginalFileSourceBlob<'source, 'ctx>),
    Durable(OriginalFileSourceBlob<'source, 'ctx>),
    Transient {
        source: &'source OriginalFileExpertSource<'ctx>,
        layer: usize,
        expert: usize,
        parts: [&'source [u8]; 3],
    },
}

mod original_file_source_blob;
use original_file_source_blob::vec_filled;
mod file_expert_source_swap_exchanges;
mod original_file_expert_source_operations;
#[cfg(windows)]
use file_expert_source_swap_exchanges::available_memory;
mod available_memory;
#[cfg(unix)]
use available_memory::available_memory;
