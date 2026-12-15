//! The ring policy of the Original prefill (`RingPolicy` default, `ring_slots`, `chunks`), the PLE read-ahead, the fuse
//! flags and the hand-off between chunks.
//! Apart from `planner`, which builds the whole schedule from this policy.

use super::{
    CopySource, Handoff, HandoffStep, JobKind, PlanStats, Planner, PleOp, PleReadAhead, RING_MAX, RingPolicy, STAGE,
    STREAM_ALL_MIN_DEFAULT, SchedOp, SourceView, StreamEntry, StreamSequence, fmt,
};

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

/// The three switches of the fuse rule: the PLE path, `gr_unfused()` and `cvec().covers(l)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuseFlags {
    pub ple_on: bool,
    pub gr_unfused: bool,
    pub cvec_covers: bool,
}

/// `fuse` of one half after its write: `!gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) &&
/// !(half == 1 && cvec().covers(l))`, `nl = half == 0 ? l : l + 1`. A fused write also computes the next half's norm
/// (`normed = true`), so the next read skips `gr_norm_rs`.
pub fn fuse_after_half(l: usize, half: usize, le: usize, flags: FuseFlags) -> bool {
    let FuseFlags { ple_on, gr_unfused, cvec_covers } = flags;
    let nl = if half == 0 { l } else { l + 1 };
    !gr_unfused && nl < le && !(half == 1 && nl == 1 && ple_on) && !(half == 1 && cvec_covers)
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
impl fmt::Display for SchedOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chunk(c) => write!(f, "H chunk {c}"),
            Self::Layer(l) => write!(f, "H layer {l}"),
            Self::StagerStart(jobs) => fmt_stager_start(jobs, f),
            Self::StagerWait(j) => write!(f, "H stager_wait {j}"),
            Self::StagerFinish => f.write_str("H stager_finish"),
            _ => self.fmt_copy_op(f),
        }
    }
}
fn fmt_stager_start(jobs: &[JobKind], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("H stager_start")?;
    for job in jobs {
        match job {
            JobKind::Unpinned => f.write_str(" U")?,
            JobKind::Transient(l, e) => write!(f, " T{l}.{e}")?,
        }
    }
    write!(f, " n={}", jobs.len())
}
impl SchedOp {
    fn fmt_copy_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CopyWaitUsed(s) => write!(f, "C wait used {s}"),
            Self::H2d { slot, src: CopySource::Blob(l, e) } => write!(f, "C h2d {slot} blob {l} {e}"),
            Self::H2d { slot, src: CopySource::Stage(j) } => write!(f, "C h2d {slot} stage {j}"),
            Self::RecordDma(j) => write!(f, "C record dma {j}"),
            Self::RecordCopied(s) => write!(f, "C record copied {s}"),
            _ => self.fmt_compute_op(f),
        }
    }
    fn fmt_compute_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ComputeWaitCopied(s) => write!(f, "K wait copied {s}"),
            Self::Compute { expert, slot: Some(s) } => write!(f, "K compute {expert} {s}"),
            Self::Compute { expert, slot: None } => write!(f, "K compute {expert} -"),
            Self::RecordUsed(s) => write!(f, "K record used {s}"),
            Self::Combine => f.write_str("K combine"),
            _ => unreachable!("handled by fmt"),
        }
    }
}
impl SourceView<'_> {
    pub(super) fn is_resident(&self, l: usize, e: usize) -> bool {
        self.cache_present && (self.resident)(l, e)
    }
}
impl StreamSequence {
    /// Every non-resident expert of every layer of `[lb, le)`, layer by layer in id order (entry k lands in ring
    /// slot `k % ring`).
    pub fn build(src: &SourceView<'_>, lb: usize, le: usize) -> Self {
        let mut entries = Vec::new();
        let mut jobs = Vec::new();
        let mut seq_start = vec![0usize; src.n_layers + 1];
        for (l, start) in seq_start.iter_mut().enumerate().take(le).skip(lb) {
            *start = entries.len();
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
        for start in seq_start.iter_mut().skip(le) {
            *start = entries.len();
        }
        Self { entries, seq_start, jobs }
    }
}
impl Default for Planner {
    fn default() -> Self {
        Self { stage_live: vec![false; RING_MAX], ops: Vec::new(), stats: PlanStats::default() }
    }
}
