//! Pure, platform-independent port of the SCHEDULING half of the Original `Prefill::run`
//! (engine/strata/src/prefill/prefill.cpp, "bool Prefill::run"): the per-chunk expert-stream plan (sequence
//! builder, `issue_until`, `give_back`, the streamed and the staged per-layer walks), the PLE row read-ahead
//! double buffer, the hyper-connection write fusion rule, the layer-split hand-off double buffer and `ring_slots`.
//!
//! Nothing here touches CUDA: the planner emits the ordered list of stream operations the Original performs
//! (copy-stream H2D copies and event records, compute-stream waits/records) so that
//!   * the Linux drivers (`original_stream_all.rs`, `mmq_original_ring.rs`, `original_expert_stager.rs`) and the
//!     runtime executor have an executable specification of the order they must reproduce, and
//!   * a ring/event simulator ([`check_trace`]) proves slot reuse safety and the absence of waits on events that
//!     have not been recorded.
//! Golden traces come from `oracle/gen_prefill_ring_trace.py`, which EXTRACTS the Original's scheduling code
//! verbatim (sequence builder, issue/give-back lambdas, stage_one, the walks, the PLE block, the fusion line) into a
//! host harness with logging cuda stubs; `tests::*golden*` replays every scenario and compares text lines.
//!
//! Issue is modelled inline (`STRATA_PREFILL_ISSUER=0`). The threaded issuer thread makes the same copy-stream calls
//! in the same order, gated by the same `consumed + ring` rule; only the interleaving with compute-stream calls on the
//! host timeline differs, which no stream observes.
//!
//! STATUS: the module is CPU-tested only; no GPU run exists for any consumer.

use std::fmt;

pub const STAGE: usize = 8;
pub const RING_MAX: usize = 512;
pub const DQ: usize = 2;
pub const MMQ_GROUP: usize = 16;
/// `stream_all_min()` default (STRATA_PREFILL_STREAM_MIN overrides).
pub const STREAM_ALL_MIN_DEFAULT: usize = 1024;

/// Inputs of `ring_slots(T)` that are not the chunk size: the `STRATA_PREFILL_RING` value as parsed by `atoi`
/// (`None` = unset), `g_ring_override` (`Prefill::set_ring_override`, 0 = none), `g_pinned_share`, the stream-all
/// threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingPolicy {
    pub env_ring: Option<i64>,
    pub ring_override: i64,
    pub pinned_share: f64,
    pub stream_all_min: usize,
}

// ---------------------------------------------------------------- the PLE row read-ahead

/// One host/stream action of the PLE block of a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PleOp {
    /// `ple_gather(c0, buf)` on the host thread (batch read of the chunk's rows into pinned buffer `buf`).
    Gather {
        c0: usize,
        buf: usize,
    },
    /// `gather_batch_device` into `ple_emb` (KAR GPU cache): the rows never go through the pinned buffers.
    GatherDevice,
    /// `cudaMemcpyAsync(ple_emb, ple_emb_host[buf])` on the compute stream.
    Upload {
        buf: usize,
    },
    RecordCopied {
        buf: usize,
    },
    /// `cudaEventSynchronize(ple_copied[buf])` on the host: that buffer's upload (a chunk ago) is done.
    SyncCopied {
        buf: usize,
    },
    /// `std::async(ple_gather)`: the next chunk is read on a thread while the GPU runs this one.
    Async,
}
/// The double-buffer state machine of lines "the PLE rows of the whole chunk, one batched SSD request".
#[derive(Clone, Debug, Default)]
pub struct PleReadAhead {
    pub gpu_cache: bool,
    /// `ple_next.valid()`: a gather for the coming chunk was started by the previous chunk.
    pending: bool,
    buf: usize,
}

// ---------------------------------------------------------------- layer split hand-off

/// The two pinned hand-off buffers of a layer split and the one outstanding next-stage chunk.
#[derive(Clone, Debug, Default)]
pub struct Handoff {
    hand_buf: usize,
    outstanding: bool,
}
/// What this stage does at the end of one chunk when it is not the last stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoffStep {
    /// Pinned buffer the rows are copied to (the next stage finished reading it two chunks ago).
    pub buffer: usize,
    /// The previous chunk's next-stage run is joined before this chunk's run is launched.
    pub join_previous: bool,
}

// ---------------------------------------------------------------- the expert-stream plan

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    /// Copied into a pinned stager buffer by a stager thread.
    Unpinned,
    /// `ExpertSource::transient`: copied by the source itself (layer, expert).
    Transient(usize, usize),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopySource {
    /// Straight from the pinned arena (`src.blob(l, e)`).
    Blob(usize, usize),
    /// Stager buffer `job % kRing`.
    Stage(usize),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedOp {
    Chunk(usize),
    Layer(usize),
    StagerStart(Vec<JobKind>),
    StagerWait(usize),
    StagerFinish,
    CopyWaitUsed(usize),
    H2d { slot: usize, src: CopySource },
    RecordDma(usize),
    RecordCopied(usize),
    ComputeWaitCopied(usize),
    Compute { expert: usize, slot: Option<usize> },
    RecordUsed(usize),
    Combine,
}

/// What the prompt path asks the expert source about one (layer, expert).
pub struct SourceView<'a> {
    pub n_layers: usize,
    pub n_expert: usize,
    /// `m.host_res && m.cache`: a static residency table exists.
    pub cache_present: bool,
    /// `host_res[l * n_expert + e] >= 0` (consulted only when `cache_present`).
    pub resident: &'a dyn Fn(usize, usize) -> bool,
    pub pinned: &'a dyn Fn(usize, usize) -> bool,
    pub transient: &'a dyn Fn(usize, usize) -> bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamEntry {
    pub layer: usize,
    pub expert: usize,
    /// `None`: DMA straight from the arena blob; `Some(j)`: stager job `j`.
    pub job: Option<usize>,
}
/// `seq`, `seq_start` and the stager's job list for one chunk (the `stream_all` branch).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSequence {
    pub entries: Vec<StreamEntry>,
    /// `n_layers + 1` entries; layers before the stage's first keep 0, as in the Original.
    pub seq_start: Vec<usize>,
    pub jobs: Vec<JobKind>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanStats {
    pub experts_dma: usize,
    pub experts_streamed: usize,
    pub experts_resident: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    RoutedIdOutOfRange,
    OrderNotAscending,
    RingTooLarge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamConfig {
    /// Slots of the layout's ring (`m.ring`).
    pub ring: usize,
    /// The stager's pinned ring depth (`STRATA_STAGER_RING`, default 16).
    pub stager_ring: usize,
    /// Rows of this chunk (`T`).
    pub rows: usize,
    pub stream_all_min: usize,
}

/// The stream configuration and the expert source one chunk is planned against.
#[derive(Clone, Copy)]
pub struct ChunkStreaming<'a> {
    pub cfg: &'a StreamConfig,
    pub src: &'a SourceView<'a>,
}

/// Persistent planner: `stage_live` outlives chunks and layers exactly as `m.stage_live` does.
pub struct Planner {
    stage_live: Vec<bool>,
    pub ops: Vec<SchedOp>,
    pub stats: PlanStats,
}

struct IssueState<'s> {
    seq: &'s StreamSequence,
    ring: usize,
    stager_ring: usize,
    issued: usize,
}

// ---------------------------------------------------------------- trace checker

#[derive(Clone, Copy, Default)]
struct Slot {
    occupied: bool,
    released: bool,
    copied_ver: u32,
    used_ver: u32,
    copy_waited_used: Option<u32>,
    compute_waited_copied: Option<u32>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceReport {
    pub copies: usize,
    pub computes: usize,
    pub releases: usize,
}

#[cfg(test)]
mod tests;

mod impl_default_for_ringpolicy;
pub use impl_default_for_ringpolicy::FuseFlags;
#[allow(unused_imports)]
pub use impl_default_for_ringpolicy::chunks;
#[allow(unused_imports)]
pub use impl_default_for_ringpolicy::fuse_after_half;
#[allow(unused_imports)]
pub use impl_default_for_ringpolicy::ring_slots;
mod impl_planner;
#[allow(unused_imports)]
pub use impl_planner::check_trace;
