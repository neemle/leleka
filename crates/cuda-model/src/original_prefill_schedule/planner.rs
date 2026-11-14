//! Planner of the original prefill expert streaming: builds the per-chunk schedule of copies, waits and computes
//! for the stream_all and staged walks, and a ring/event checker that rejects unsafe slot reuse in a planned trace.

use super::{
    ChunkStreaming, CopySource, IssueState, JobKind, PlanError, Planner, RING_MAX, STAGE, SchedOp, Slot, SourceView,
    StreamConfig, StreamSequence, TraceReport,
};

impl Planner {
    pub fn new() -> Self {
        Self::default()
    }
    pub(super) fn push(&mut self, op: SchedOp) {
        self.ops.push(op);
    }

    /// `issue_until(limit)` of the Original.
    pub(super) fn issue_until(&mut self, st: &mut IssueState<'_>, limit: usize) {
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
        ctx: ChunkStreaming<'_>,
        layers: std::ops::Range<usize>,
        orders: &[Vec<usize>],
    ) -> Result<(), PlanError> {
        let ChunkStreaming { cfg, src } = ctx;
        let (lb, le) = (layers.start, layers.end);
        check_config(cfg)?;
        self.push(SchedOp::Chunk(chunk_index));
        let stream_all = is_stream_all(cfg);
        let seq = chunk_sequence(src, lb, le, stream_all);
        if stream_all && !seq.jobs.is_empty() {
            self.push(SchedOp::StagerStart(seq.jobs.clone()));
        }
        let mut st = IssueState { seq: &seq, ring: cfg.ring, stager_ring: cfg.stager_ring, issued: 0 };
        if stream_all {
            self.issue_until(&mut st, cfg.ring);
        }
        for l in lb..le {
            self.plan_layer(&mut st, ctx, l, &orders[l - lb])?;
        }
        if stream_all {
            self.push(SchedOp::StagerFinish); // chunk_stager_done, destroyed with the chunk
        }
        Ok(())
    }

    /// One layer of a chunk: its routed order is checked, then walked and combined.
    fn plan_layer(
        &mut self,
        st: &mut IssueState<'_>,
        ctx: ChunkStreaming<'_>,
        l: usize,
        order: &[usize],
    ) -> Result<(), PlanError> {
        let ChunkStreaming { cfg, src } = ctx;
        let stream_all = is_stream_all(cfg);
        if order.windows(2).any(|w| w[0] >= w[1]) {
            return Err(PlanError::OrderNotAscending);
        }
        if order.iter().any(|e| *e >= src.n_expert) {
            return Err(PlanError::RoutedIdOutOfRange);
        }
        self.push(SchedOp::Layer(l));
        if stream_all {
            self.streamed_walk(st, src, l, order);
        } else {
            self.staged_walk(ctx, l, order);
        }
        self.push(SchedOp::Combine);
        if !stream_all {
            self.push(SchedOp::StagerFinish); // StagerDone stager_done, destroyed with the layer's block
        }
        Ok(())
    }

    /// `release_to(e_stop)` + the consumer loop of the streamed walk (prefill.cpp "the streamed walk").
    pub(super) fn streamed_walk(&mut self, st: &mut IssueState<'_>, src: &SourceView<'_>, l: usize, order: &[usize]) {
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
    pub(super) fn staged_walk(&mut self, ctx: ChunkStreaming<'_>, l: usize, order: &[usize]) {
        let src = ctx.src;
        let n = order.len();
        let (job_of, jobs) = staging_jobs(src, l, order);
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
                    stage_of[staged] = Some(self.stage_copy(ctx, (l, e), &mut stage_next, job_of[staged]));
                }
                staged += 1;
            }
            self.compute_staged(order[j], stage_of[j]);
        }
    }

    /// Copies expert `e` of layer `l` into the next staging slot (a pinned blob straight, otherwise from its stager
    /// job); returns the slot.
    fn stage_copy(
        &mut self,
        ctx: ChunkStreaming<'_>,
        (l, e): (usize, usize),
        stage_next: &mut usize,
        job: Option<usize>,
    ) -> usize {
        let ChunkStreaming { cfg, src } = ctx;
        let slot = *stage_next;
        *stage_next = (*stage_next + 1) % STAGE;
        if (src.pinned)(l, e) {
            if self.stage_live[slot] {
                self.push(SchedOp::CopyWaitUsed(slot));
            }
            self.push(SchedOp::H2d { slot, src: CopySource::Blob(l, e) });
            self.stats.experts_dma += 1;
        } else {
            let job = job.expect("non-resident, non-pinned experts have a job");
            self.push(SchedOp::StagerWait(job));
            if self.stage_live[slot] {
                self.push(SchedOp::CopyWaitUsed(slot));
            }
            self.push(SchedOp::H2d { slot, src: CopySource::Stage(job % cfg.stager_ring) });
            self.push(SchedOp::RecordDma(job % cfg.stager_ring));
        }
        self.push(SchedOp::RecordCopied(slot));
        self.stage_live[slot] = true;
        self.stats.experts_streamed += 1;
        slot
    }

    fn compute_staged(&mut self, e: usize, slot: Option<usize>) {
        match slot {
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

/// Whether the chunk takes the `stream_all` sequence: a ring beyond `STAGE` and enough rows.
fn is_stream_all(cfg: &StreamConfig) -> bool {
    cfg.ring > STAGE && cfg.rows >= cfg.stream_all_min
}

fn check_config(cfg: &StreamConfig) -> Result<(), PlanError> {
    if cfg.ring > RING_MAX || cfg.ring == 0 || cfg.stager_ring == 0 {
        return Err(PlanError::RingTooLarge);
    }
    Ok(())
}

/// The `stream_all` sequence of the chunk's layers, or an empty one when the chunk is walked layer by layer.
fn chunk_sequence(src: &SourceView<'_>, lb: usize, le: usize, stream_all: bool) -> StreamSequence {
    if stream_all {
        StreamSequence::build(src, lb, le)
    } else {
        StreamSequence { entries: vec![], seq_start: vec![0; src.n_layers + 1], jobs: vec![] }
    }
}

/// Per ordered expert its stager job index (`None` when resident or pinned), and the jobs themselves.
fn staging_jobs(src: &SourceView<'_>, l: usize, order: &[usize]) -> (Vec<Option<usize>>, Vec<JobKind>) {
    let mut job_of: Vec<Option<usize>> = vec![None; order.len()];
    let mut jobs = Vec::new();
    for (j, &e) in order.iter().enumerate() {
        if src.is_resident(l, e) || (src.pinned)(l, e) {
            continue;
        }
        job_of[j] = Some(jobs.len());
        jobs.push(if (src.transient)(l, e) { JobKind::Transient(l, e) } else { JobKind::Unpinned });
    }
    (job_of, jobs)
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
        check_op(&mut slots, &mut report, op).map_err(|m| format!("op {i} ({op}): {m}"))?;
    }
    if let Some(s) = slots.iter().position(|s| s.occupied && !s.released) {
        return Err(format!("slot {s} still holds an unreleased copy at the end of the trace"));
    }
    Ok(report)
}

fn check_op(slots: &mut [Slot], report: &mut TraceReport, op: &SchedOp) -> Result<(), &'static str> {
    match *op {
        SchedOp::CopyWaitUsed(s) => {
            if slots[s].used_ver == 0 {
                return Err("wait on a `used` event that was never recorded");
            }
            slots[s].copy_waited_used = Some(slots[s].used_ver);
            Ok(())
        }
        SchedOp::H2d { slot, .. } => check_copy_in(&mut slots[slot], report),
        SchedOp::RecordCopied(s) => {
            slots[s].copied_ver += 1;
            Ok(())
        }
        SchedOp::ComputeWaitCopied(s) => {
            if slots[s].copied_ver == 0 {
                return Err("wait on a `copied` event that was never recorded");
            }
            slots[s].compute_waited_copied = Some(slots[s].copied_ver);
            Ok(())
        }
        SchedOp::Compute { slot: Some(s), .. } => check_compute(&slots[s], report),
        SchedOp::RecordUsed(s) => check_release(&mut slots[s], report),
        _ => Ok(()),
    }
}

fn check_copy_in(st: &mut Slot, report: &mut TraceReport) -> Result<(), &'static str> {
    if st.occupied {
        if !st.released {
            return Err("slot overwritten before its previous occupant was released");
        }
        if st.copy_waited_used != Some(st.used_ver) {
            return Err("copy stream did not wait for the release of the previous occupant");
        }
    }
    st.occupied = true;
    st.released = false;
    st.compute_waited_copied = None;
    report.copies += 1;
    Ok(())
}

fn check_compute(st: &Slot, report: &mut TraceReport) -> Result<(), &'static str> {
    if !st.occupied || st.released {
        return Err("compute reads a slot that holds no unreleased copy");
    }
    if st.compute_waited_copied != Some(st.copied_ver) {
        return Err("compute did not wait for this slot's copy");
    }
    report.computes += 1;
    Ok(())
}

fn check_release(st: &mut Slot, report: &mut TraceReport) -> Result<(), &'static str> {
    if !st.occupied || st.released {
        return Err("release of a slot that holds no unreleased copy");
    }
    st.used_ver += 1;
    st.released = true;
    report.releases += 1;
    Ok(())
}
