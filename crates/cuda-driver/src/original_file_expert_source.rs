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
const LAYERS: usize = 48;
const EXPERTS: usize = 512;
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

mod impl_default_for_originalresidentoptions;
#[allow(unused_imports)]
use impl_default_for_originalresidentoptions::atoi;
#[allow(unused_imports)]
use impl_default_for_originalresidentoptions::key;
#[allow(unused_imports)]
use impl_default_for_originalresidentoptions::vec_filled;
mod impl_originalfileexpertsource;
mod impl_drop_for_originalfileexpertsource;
#[cfg(windows)]
#[allow(unused_imports)]
use impl_drop_for_originalfileexpertsource::available_memory;
mod available_memory_fn;
#[cfg(unix)]
#[allow(unused_imports)]
use available_memory_fn::available_memory;
