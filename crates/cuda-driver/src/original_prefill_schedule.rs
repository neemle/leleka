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
impl Default for RingPolicy {
    fn default() -> Self {
        Self { env_ring: None, ring_override: 0, pinned_share: 1.0, stream_all_min: STREAM_ALL_MIN_DEFAULT }
    }
}
/// Literal `ring_slots(T)` (CUDA build). `r = env ? atoi(env) : override > 0 ? override : (share >= 0.9 ? 384 : 96)`;
/// an explicit environment value equal to `STAGE` selects routed-only staging even for large chunks; otherwise the
/// ring is clamped to `[16, RING_MAX]` for chunks from `stream_all_min` and is `STAGE` below it.
pub fn ring_slots(t: usize, policy: &RingPolicy) -> usize {
    let r = match policy.env_ring {
        Some(v) => v,
        None if policy.ring_override > 0 => policy.ring_override,
        None => {
            if policy.pinned_share >= 0.9 {
                384
            } else {
                96
            }
        }
    };
    if policy.env_ring.is_some() && r == STAGE as i64 {
        return STAGE;
    }
    let big = r.clamp(16, RING_MAX as i64) as usize;
    if t >= policy.stream_all_min { big } else { STAGE }
}

/// `for (c0 = 0; c0 < n; c0 += m.T)`: `(c0, T, p0)` per chunk, `T = min(m.T, n - c0)`, `p0 = pos0 + c0`.
pub fn chunks(n: usize, chunk: usize, pos0: usize) -> Vec<(usize, usize, usize)> {
    assert!(chunk > 0);
    let mut out = Vec::new();
    let mut c0 = 0;
    while c0 < n {
        out.push((c0, chunk.min(n - c0), pos0 + c0));
        c0 += chunk;
    }
    out
}

// ---------------------------------------------------------------- the PLE row read-ahead

/// One host/stream action of the PLE block of a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PleOp {
    /// `ple_gather(c0, buf)` on the host thread (batch read of the chunk's rows into pinned buffer `buf`).
    Gather { c0: usize, buf: usize },
    /// `gather_batch_device` into `ple_emb` (KAR GPU cache): the rows never go through the pinned buffers.
    GatherDevice,
    /// `cudaMemcpyAsync(ple_emb, ple_emb_host[buf])` on the compute stream.
    Upload { buf: usize },
    RecordCopied { buf: usize },
    /// `cudaEventSynchronize(ple_copied[buf])` on the host: that buffer's upload (a chunk ago) is done.
    SyncCopied { buf: usize },
    /// `std::async(ple_gather)`: the next chunk is read on a thread while the GPU runs this one.
    Async,
}
impl fmt::Display for PleOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gather { c0, buf } => write!(f, "H ple_gather {c0} {buf}"),
            Self::GatherDevice => f.write_str("K ple_gather_device"),
            Self::Upload { buf } => write!(f, "K upload ple_emb {buf}"),
            Self::RecordCopied { buf } => write!(f, "K record ple_copied {buf}"),
            Self::SyncCopied { buf } => write!(f, "H sync ple_copied {buf}"),
            Self::Async => f.write_str("H ple_async"),
        }
    }
}
/// The double-buffer state machine of lines "the PLE rows of the whole chunk, one batched SSD request".
#[derive(Clone, Debug, Default)]
pub struct PleReadAhead {
    pub gpu_cache: bool,
    /// `ple_next.valid()`: a gather for the coming chunk was started by the previous chunk.
    pending: bool,
    buf: usize,
}
impl PleReadAhead {
    pub fn new(gpu_cache: bool) -> Self {
        Self { gpu_cache, pending: false, buf: 0 }
    }
    /// Ops of chunk `c0` of an `n`-token prompt with chunk size `chunk`; the deferred read of a previous chunk's
    /// `std::async` is completed here (`ple_next.get()`), which is where its gather lands on the timeline.
    pub fn chunk(&mut self, c0: usize, n: usize, chunk: usize) -> Vec<PleOp> {
        let mut ops = Vec::new();
        if self.gpu_cache {
            ops.push(PleOp::Gather { c0, buf: 0 });
            ops.push(PleOp::GatherDevice);
            return ops;
        }
        if !self.pending {
            ops.push(PleOp::Gather { c0, buf: self.buf });
        } else {
            // ple_next.get(): the gather started with the previous chunk's index runs/completes now
            ops.push(PleOp::Gather { c0, buf: self.buf });
            self.pending = false;
        }
        ops.push(PleOp::Upload { buf: self.buf });
        ops.push(PleOp::RecordCopied { buf: self.buf });
        if c0 + chunk < n {
            ops.push(PleOp::SyncCopied { buf: self.buf ^ 1 });
            ops.push(PleOp::Async);
            self.pending = true;
        }
        self.buf ^= 1;
        ops
    }
}

// ---------------------------------------------------------------- hyper-connection write fusion

/// `fuse` of one half after its write: `!gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) &&
/// !(half == 1 && cvec().covers(l))`, `nl = half == 0 ? l : l + 1`. A fused write also computes the next half's norm
/// (`normed = true`), so the next read skips `gr_norm_rs`.
pub fn fuse_after_half(l: usize, half: usize, le: usize, ple_on: bool, gr_unfused: bool, cvec_covers: bool) -> bool {
    let nl = if half == 0 { l } else { l + 1 };
    !gr_unfused && nl < le && !(half == 1 && nl == 1 && ple_on) && !(half == 1 && cvec_covers)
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
impl Handoff {
    pub fn end_of_chunk(&mut self) -> HandoffStep {
        let step = HandoffStep { buffer: self.hand_buf, join_previous: self.outstanding };
        self.outstanding = true;
        self.hand_buf ^= 1;
        step
    }
    /// After the last chunk: `if (next_run.valid() && !next_run.get())`.
    pub fn finish(&mut self) -> bool {
        std::mem::take(&mut self.outstanding)
    }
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
impl fmt::Display for SchedOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chunk(c) => write!(f, "H chunk {c}"),
            Self::Layer(l) => write!(f, "H layer {l}"),
            Self::StagerStart(jobs) => {
                f.write_str("H stager_start")?;
                for job in jobs {
                    match job {
                        JobKind::Unpinned => f.write_str(" U")?,
                        JobKind::Transient(l, e) => write!(f, " T{l}.{e}")?,
                    }
                }
                write!(f, " n={}", jobs.len())
            }
            Self::StagerWait(j) => write!(f, "H stager_wait {j}"),
            Self::StagerFinish => f.write_str("H stager_finish"),
            Self::CopyWaitUsed(s) => write!(f, "C wait used {s}"),
            Self::H2d { slot, src: CopySource::Blob(l, e) } => write!(f, "C h2d {slot} blob {l} {e}"),
            Self::H2d { slot, src: CopySource::Stage(j) } => write!(f, "C h2d {slot} stage {j}"),
            Self::RecordDma(j) => write!(f, "C record dma {j}"),
            Self::RecordCopied(s) => write!(f, "C record copied {s}"),
            Self::ComputeWaitCopied(s) => write!(f, "K wait copied {s}"),
            Self::Compute { expert, slot: Some(s) } => write!(f, "K compute {expert} {s}"),
            Self::Compute { expert, slot: None } => write!(f, "K compute {expert} -"),
            Self::RecordUsed(s) => write!(f, "K record used {s}"),
            Self::Combine => f.write_str("K combine"),
        }
    }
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
impl SourceView<'_> {
    fn is_resident(&self, l: usize, e: usize) -> bool {
        self.cache_present && (self.resident)(l, e)
    }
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
impl StreamSequence {
    /// Every non-resident expert of every layer of `[lb, le)`, layer by layer in id order (entry k lands in ring
    /// slot `k % ring`).
    pub fn build(src: &SourceView<'_>, lb: usize, le: usize) -> Self {
        let mut entries = Vec::new();
        let mut jobs = Vec::new();
        let mut seq_start = vec![0usize; src.n_layers + 1];
        for l in lb..le {
            seq_start[l] = entries.len();
            for e in 0..src.n_expert {
                if src.is_resident(l, e) {
                    continue;
                }
                let job = if (src.transient)(l, e) {
                    jobs.push(JobKind::Transient(l, e));
                    Some(jobs.len() - 1)
                } else if !(src.pinned)(l, e) {
                    jobs.push(JobKind::Unpinned);
                    Some(jobs.len() - 1)
                } else {
                    None
                };
                entries.push(StreamEntry { layer: l, expert: e, job });
            }
        }
        for l in le..=src.n_layers {
            seq_start[l] = entries.len();
        }
        Self { entries, seq_start, jobs }
    }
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

/// Persistent planner: `stage_live` outlives chunks and layers exactly as `m.stage_live` does.
pub struct Planner {
    stage_live: Vec<bool>,
    pub ops: Vec<SchedOp>,
    pub stats: PlanStats,
}
impl Default for Planner {
    fn default() -> Self {
        Self { stage_live: vec![false; RING_MAX], ops: Vec::new(), stats: PlanStats::default() }
    }
}

struct IssueState<'s> {
    seq: &'s StreamSequence,
    ring: usize,
    stager_ring: usize,
    issued: usize,
}

impl Planner {
    pub fn new() -> Self {
        Self::default()
    }
    fn push(&mut self, op: SchedOp) {
        self.ops.push(op);
    }

    /// `issue_until(limit)` of the Original.
    fn issue_until(&mut self, st: &mut IssueState<'_>, limit: usize) {
        let limit = limit.min(st.seq.entries.len());
        while st.issued < limit {
            let en = st.seq.entries[st.issued];
            let slot = st.issued % st.ring;
            if self.stage_live[slot] {
                self.push(SchedOp::CopyWaitUsed(slot));
            }
            match en.job {
                None => {
                    self.push(SchedOp::H2d { slot, src: CopySource::Blob(en.layer, en.expert) });
                    self.stats.experts_dma += 1;
                }
                Some(j) => {
                    self.push(SchedOp::StagerWait(j));
                    self.push(SchedOp::H2d { slot, src: CopySource::Stage(j % st.stager_ring) });
                    self.push(SchedOp::RecordDma(j % st.stager_ring));
                }
            }
            self.push(SchedOp::RecordCopied(slot));
            self.stage_live[slot] = true;
            self.stats.experts_streamed += 1;
            st.issued += 1;
        }
    }

    /// One chunk's whole expert schedule: the `stream_all` sequence (when `cfg.ring > STAGE`, `rows >=
    /// stream_all_min` and a source exists) or the per-layer staged walks, for `orders[l - lb]` = the routed
    /// experts of layer `l` in ascending id order (`order`, built from the host grouping counts).
    pub fn plan_chunk(
        &mut self,
        chunk_index: usize,
        cfg: &StreamConfig,
        src: &SourceView<'_>,
        lb: usize,
        le: usize,
        orders: &[Vec<usize>],
    ) -> Result<(), PlanError> {
        if cfg.ring > RING_MAX || cfg.ring == 0 || cfg.stager_ring == 0 {
            return Err(PlanError::RingTooLarge);
        }
        self.push(SchedOp::Chunk(chunk_index));
        let stream_all = cfg.ring > STAGE && cfg.rows >= cfg.stream_all_min;
        let seq = if stream_all { StreamSequence::build(src, lb, le) } else { StreamSequence { entries: vec![], seq_start: vec![0; src.n_layers + 1], jobs: vec![] } };
        if stream_all && !seq.jobs.is_empty() {
            self.push(SchedOp::StagerStart(seq.jobs.clone()));
        }
        let mut st = IssueState { seq: &seq, ring: cfg.ring, stager_ring: cfg.stager_ring, issued: 0 };
        if stream_all {
            self.issue_until(&mut st, cfg.ring);
        }
        for l in lb..le {
            let order = &orders[l - lb];
            if order.windows(2).any(|w| w[0] >= w[1]) {
                return Err(PlanError::OrderNotAscending);
            }
            if order.iter().any(|e| *e >= src.n_expert) {
                return Err(PlanError::RoutedIdOutOfRange);
            }
            self.push(SchedOp::Layer(l));
            if stream_all {
                self.streamed_walk(&mut st, src, l, order);
            } else {
                self.staged_walk(cfg, src, l, order);
            }
            self.push(SchedOp::Combine);
            if !stream_all {
                self.push(SchedOp::StagerFinish); // StagerDone stager_done, destroyed with the layer's block
            }
        }
        if stream_all {
            self.push(SchedOp::StagerFinish); // chunk_stager_done, destroyed with the chunk
        }
        Ok(())
    }

    /// `release_to(e_stop)` + the consumer loop of the streamed walk (prefill.cpp "the streamed walk").
    fn streamed_walk(&mut self, st: &mut IssueState<'_>, src: &SourceView<'_>, l: usize, order: &[usize]) {
        let mut k = st.seq.seq_start[l];
        let kend = st.seq.seq_start[l + 1];
        let ring = st.ring;
        macro_rules! release_to {
            ($stop:expr) => {
                while k < kend && st.seq.entries[k].expert < $stop {
                    self.push(SchedOp::RecordUsed(k % ring));
                    k += 1;
                    self.issue_until(st, k + ring);
                }
            };
        }
        for &e in order {
            release_to!(e);
            if k < kend && st.seq.entries[k].expert == e {
                let slot = k % ring;
                self.push(SchedOp::ComputeWaitCopied(slot));
                self.push(SchedOp::Compute { expert: e, slot: Some(slot) });
                self.push(SchedOp::RecordUsed(slot)); // inside compute(): after the blob's last read
                k += 1;
                self.issue_until(st, k + ring);
            } else {
                self.stats.experts_resident += 1;
                self.push(SchedOp::Compute { expert: e, slot: None });
            }
        }
        release_to!(src.n_expert);
    }

    /// The `!stream_all` layer: lookahead `STAGE - 1` staging through the 8 routed-only slots.
    fn staged_walk(&mut self, cfg: &StreamConfig, src: &SourceView<'_>, l: usize, order: &[usize]) {
        let n = order.len();
        let mut job_of: Vec<Option<usize>> = vec![None; n];
        let mut jobs = Vec::new();
        for (j, &e) in order.iter().enumerate() {
            if src.is_resident(l, e) || (src.pinned)(l, e) {
                continue;
            }
            job_of[j] = Some(jobs.len());
            jobs.push(if (src.transient)(l, e) { JobKind::Transient(l, e) } else { JobKind::Unpinned });
        }
        if !jobs.is_empty() {
            self.push(SchedOp::StagerStart(jobs));
        }
        let mut stage_next = 0usize;
        let mut stage_of: Vec<Option<usize>> = vec![None; n];
        let mut staged = 0usize;
        let lookahead = STAGE - 1;
        for j in 0..n {
            while staged < n && staged <= j + lookahead {
                let e = order[staged];
                if !src.is_resident(l, e) {
                    let slot = stage_next;
                    stage_next = (stage_next + 1) % STAGE;
                    if (src.pinned)(l, e) {
                        if self.stage_live[slot] {
                            self.push(SchedOp::CopyWaitUsed(slot));
                        }
                        self.push(SchedOp::H2d { slot, src: CopySource::Blob(l, e) });
                        self.stats.experts_dma += 1;
                    } else {
                        let job = job_of[staged].expect("non-resident, non-pinned experts have a job");
                        self.push(SchedOp::StagerWait(job));
                        if self.stage_live[slot] {
                            self.push(SchedOp::CopyWaitUsed(slot));
                        }
                        self.push(SchedOp::H2d { slot, src: CopySource::Stage(job % cfg.stager_ring) });
                        self.push(SchedOp::RecordDma(job % cfg.stager_ring));
                    }
                    self.push(SchedOp::RecordCopied(slot));
                    self.stage_live[slot] = true;
                    stage_of[staged] = Some(slot);
                    self.stats.experts_streamed += 1;
                }
                staged += 1;
            }
            let e = order[j];
            match stage_of[j] {
                None => {
                    self.stats.experts_resident += 1;
                    self.push(SchedOp::Compute { expert: e, slot: None });
                }
                Some(slot) => {
                    self.push(SchedOp::ComputeWaitCopied(slot));
                    self.push(SchedOp::Compute { expert: e, slot: Some(slot) });
                    self.push(SchedOp::RecordUsed(slot));
                }
            }
        }
    }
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
/// Ring/event simulator over a planned trace (any number of chunks). Verifies, in host issue order:
///  * a `wait used[s]` never refers to an event that has not been recorded yet;
///  * a slot is overwritten (H2D) only after its previous occupant was released (`record used`) AND the copy stream's
///    wait captured exactly that release;
///  * a compute reads a slot only after waiting on the `copied` record of its own copy, before it is released;
///  * every slot is released before the trace ends and every copy was released exactly once.
pub fn check_trace(ops: &[SchedOp]) -> Result<TraceReport, String> {
    let mut slots = vec![Slot::default(); RING_MAX];
    let mut report = TraceReport::default();
    for (i, op) in ops.iter().enumerate() {
        let at = |m: &str| format!("op {i} ({op}): {m}");
        match *op {
            SchedOp::CopyWaitUsed(s) => {
                if slots[s].used_ver == 0 {
                    return Err(at("wait on a `used` event that was never recorded"));
                }
                slots[s].copy_waited_used = Some(slots[s].used_ver);
            }
            SchedOp::H2d { slot, .. } => {
                let st = &mut slots[slot];
                if st.occupied {
                    if !st.released {
                        return Err(at("slot overwritten before its previous occupant was released"));
                    }
                    if st.copy_waited_used != Some(st.used_ver) {
                        return Err(at("copy stream did not wait for the release of the previous occupant"));
                    }
                }
                st.occupied = true;
                st.released = false;
                st.compute_waited_copied = None;
                report.copies += 1;
            }
            SchedOp::RecordCopied(s) => slots[s].copied_ver += 1,
            SchedOp::ComputeWaitCopied(s) => {
                if slots[s].copied_ver == 0 {
                    return Err(at("wait on a `copied` event that was never recorded"));
                }
                slots[s].compute_waited_copied = Some(slots[s].copied_ver);
            }
            SchedOp::Compute { slot: Some(s), .. } => {
                let st = &slots[s];
                if !st.occupied || st.released {
                    return Err(at("compute reads a slot that holds no unreleased copy"));
                }
                if st.compute_waited_copied != Some(st.copied_ver) {
                    return Err(at("compute did not wait for this slot's copy"));
                }
                report.computes += 1;
            }
            SchedOp::RecordUsed(s) => {
                let st = &mut slots[s];
                if !st.occupied || st.released {
                    return Err(at("release of a slot that holds no unreleased copy"));
                }
                st.used_ver += 1;
                st.released = true;
                report.releases += 1;
            }
            _ => {}
        }
    }
    if let Some(s) = slots.iter().position(|s| s.occupied && !s.released) {
        return Err(format!("slot {s} still holds an unreleased copy at the end of the trace"));
    }
    Ok(report)
}

#[cfg(test)]
mod tests;
