//! Resident-mode prepare of the Original QSA prompt device: admits a chunk, projects it, runs the index program in the
//! private resident image and rolls it back to the checkpoint on failure; also the resident selection accessors.

use super::{
    ArenaRows, CAP, Context, DeviceBuffer, Error, IndexProgramSpans, NativeBatchWorkspace, OriginalDeviceGrRead,
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaPromptDevice, OriginalQsaPromptWeights,
    OriginalQsaResidentIndex, OriginalQsaResidentSelection, PrefillPhase, ProjectionSpans, ProjectionWeight,
    QsaPromptIndexWorkspace, QsaWidths, RESERVE, ResidentContinuation, Result, S, arena_span, combine, common, ffi,
};
use crate::Dims;
use leleka_context::geometry::QsaGeometry;

/// The spans the resident index program reads and writes for one chunk.
struct ResidentSpans {
    out: [ffi::BufferHandle; 5],
    raw: ffi::BufferHandle,
    qfull: ffi::BufferHandle,
    iq: ffi::BufferHandle,
}
/// One resident index run: the first position, the row count, the norm weights, the spans and the clock of the
/// command profile (`None` when it is off).
struct ResidentJob {
    p: usize,
    p0: u32,
    t: usize,
    gamma: [ffi::BufferHandle; 4],
    spans: ResidentSpans,
    mark: Option<std::time::Instant>,
}
/// What a failed resident run must undo: the checkpoint to restore and the raw rows that were retained for it.
struct ResidentRollback<'a, 'ctx> {
    start: &'a OriginalQsaIndexCheckpoint<'ctx>,
    raw_rows: DeviceBuffer<'ctx>,
}
/// Charge the time since `mark` to the `index` entry of the QSA command profile and restart the clock (a no-op when
/// profiling is off, when `mark` is `None`).
pub(super) fn lap(mark: &mut Option<std::time::Instant>, index: usize, label: &'static str) {
    if let Some(at) = mark {
        crate::command_profile::add("qsa", index, label, at.elapsed());
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        *at = std::time::Instant::now();
    }
}
impl ResidentJob {
    /// Run the index program in the resident image; the owner stays in flight and unpublished.
    fn run_index<'ctx>(
        &self,
        resident: &mut OriginalQsaResidentIndex<'ctx>,
        index: &mut QsaPromptIndexWorkspace<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        resident.in_flight = true;
        resident.unpublished = true;
        let (s, t) = (&self.spans, self.t as u32);
        let rows = ArenaRows {
            first_position: self.p0,
            row_count: t,
            raw_scores: s.raw,
            full_query: s.qfull,
            index_query: s.iq,
        };
        let spans = IndexProgramSpans { norm_weights: self.gamma, outputs: s.out };
        resident.placed(index, |w| w.run_resident_arena(rows, spans, ws, false))
    }
}
impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn prepare_resident<'lease, 'index, 'weights, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        from: ResidentContinuation<'index, '_, 'ctx>,
        weights: OriginalQsaPromptWeights<'weights, 'ctx>,
    ) -> Result<OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>> {
        let ResidentContinuation { resident, prior } = from;
        let (p, p0, t) = self.resident_bounds(&read, resident, prior)?;
        let start = resident.checkpoint(ws)?;
        let raw_rows = self.context.allocate(t * self.widths().index_dim * 4)?;
        let (w, gamma) = self.admit(&read, &weights, ws)?;
        let mark = self.project_resident(&read, ws, &w, &weights)?;
        let mut job = ResidentJob { p, p0, t, gamma, spans: self.run_spans(&read, t)?, mark };
        let raw_rows = self.run_resident(resident, ws, &mut job, ResidentRollback { start: &start, raw_rows })?;
        let gamma = weights.norms[3];
        let batch = OriginalQsaIndexBatch { owner: resident, start, raw: Some(raw_rows), gamma, rows: t };
        Ok(OriginalQsaResidentSelection { owner: self, read, p0, batch })
    }
    /// The first position `p`, its `u32` form and the row count `t` of a resident chunk, once the index, the chunk and
    /// the device budget admit it.
    fn resident_bounds(
        &self,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
        resident: &OriginalQsaResidentIndex<'ctx>,
        prior: &OriginalQsaIndexCheckpoint<'ctx>,
    ) -> Result<(usize, u32, usize)> {
        self.check_resident_idle(resident, prior)?;
        let p = prior.next_position();
        let p0 = u32::try_from(p).map_err(|_| Error::InvalidQwenShape)?;
        let t = read.rows();
        if t == 0 || t > self.capacity {
            return Err(Error::InvalidQwenShape);
        }
        if p.checked_add(t).is_none_or(|end| end > self.context.serving_geometry().cells()) {
            return Err(Error::InvalidQwenShape);
        }
        self.admit_budget(t)?;
        Ok((p, p0, t))
    }
    /// The index is valid, idle and stands at the checkpoint, on this device's context.
    fn check_resident_idle(
        &self,
        resident: &OriginalQsaResidentIndex<'ctx>,
        prior: &OriginalQsaIndexCheckpoint<'ctx>,
    ) -> Result<()> {
        resident.validate_checkpoint(prior)?;
        if resident.in_flight
            || resident.unpublished
            || resident.next_position() != prior.next_position()
            || !std::ptr::eq(resident.context, self.context)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn admit_budget(&self, t: usize) -> Result<()> {
        let needed = (t * self.widths().index_dim * 4).checked_add(2564 + RESERVE).ok_or(Error::BudgetExceeded)?;
        if self.context.allocated_bytes().checked_add(needed).is_none_or(|x| x > self.context.budget_bytes())
            || self.context.memory_info()?.0 < needed
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// The five projections of a resident chunk; the clock of the command profile (`None` when it is off) after them.
    fn project_resident(
        &mut self,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        w: &[ffi::BufferHandle; 6],
        weights: &OriginalQsaPromptWeights<'_, 'ctx>,
    ) -> Result<Option<std::time::Instant>> {
        let m = self.widths();
        let half = common(read, S::MixedHalf, m.n * 2)?;
        let high = common(read, S::MixedHigh, m.n * 2)?;
        let mut mark = crate::command_profile::enabled().then(std::time::Instant::now);
        let rows = [("Kc", m.kv), ("Vc", m.kv), ("Qf", m.q_full()), ("idx_raw", m.index_dim), ("q_idx", m.index_query)];
        for (i, (name, n)) in rows.into_iter().enumerate() {
            let kind = if i < 3 { weights.kinds[i] } else { None };
            // a quantized matrix multiplies the FP16 rows, a BF16 one the high (and low) BF16 rows
            let x = if kind.is_some() { half } else { high };
            let weight = ProjectionWeight { handle: w[i], kind, output_width: n, input_width: m.n };
            self.project(read, ws, weight, ProjectionSpans { input: x, output: arena_span(read, name, n * 4)? })?;
            lap(&mut mark, i + 1, ["proj K", "proj V", "proj Q", "proj idxK", "proj idxQ"][i]);
        }
        Ok(mark)
    }
    fn run_spans(&self, read: &OriginalDeviceGrRead<'_, '_, 'ctx>, t: usize) -> Result<ResidentSpans> {
        let steps = self.resident_steps(t)?;
        let m = self.widths();
        let out = [
            arena_span(read, "Kc", m.kv * 4)?,
            arena_span(read, "Vc", m.kv * 4)?,
            arena_span(read, "q", m.attended * 4)?,
            arena_span(read, "sel_ids", CAP * 4)?,
            steps,
        ];
        let raw = arena_span(read, "idx_raw", m.index_dim * 4)?;
        let qfull = arena_span(read, "Qf", m.q_full() * 4)?;
        let iq = arena_span(read, "q_idx", m.index_query * 4)?;
        Ok(ResidentSpans { out, raw, qfull, iq })
    }
    fn resident_steps(&self, t: usize) -> Result<ffi::BufferHandle> {
        self.own(self.steps.as_ref().ok_or(Error::ContextPoisoned)?, self.capacity * 16, 4)?.checked_subspan(
            self.capacity * 16,
            0,
            t * 16,
        )
    }
    /// Run the index program, then copy the raw rows into the retained buffer. A failure of either puts the private
    /// image back to `start`.
    fn run_resident(
        &mut self,
        resident: &mut OriginalQsaResidentIndex<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        job: &mut ResidentJob,
        rollback: ResidentRollback<'_, 'ctx>,
    ) -> Result<DeviceBuffer<'ctx>> {
        let ResidentRollback { start, raw_rows } = rollback;
        let index = self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        let operation = job.run_index(resident, index, ws);
        lap(&mut job.mark, 6, "index+norm+rope run");
        let copied = match operation {
            Ok(()) => {
                let retained = raw_rows.handle.ok_or(Error::ContextPoisoned)?;
                resident.copy_ranges(ws, &[(job.spans.raw, retained, job.t * self.widths().index_dim * 4)])
            }
            Err(primary) => Err(primary),
        };
        if let Err(primary) = copied {
            return self.abort_resident(resident, ws, ResidentRollback { start, raw_rows }, primary);
        }
        lap(&mut job.mark, 7, "copy raw rows");
        resident.provisional_end(job.p + job.t);
        Ok(raw_rows)
    }
    /// Put the private image back to `start` after `primary`; the raw rows are leaked on a poisoned context.
    fn abort_resident<T>(
        &self,
        resident: &mut OriginalQsaResidentIndex<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        rollback: ResidentRollback<'_, 'ctx>,
        primary: Error,
    ) -> Result<T> {
        let ResidentRollback { start, raw_rows } = rollback;
        let cleanup = resident.restore_private(ws, start);
        if cleanup.is_ok() {
            resident.in_flight = false;
        }
        if self.context.is_poisoned() {
            std::mem::forget(raw_rows)
        } else {
            drop(raw_rows)
        }
        combine(Err(primary), cleanup)
    }
}
impl<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>
    OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>
{
    pub fn rows(&self) -> usize {
        self.read.rows()
    }
    pub fn first_position(&self) -> usize {
        self.p0 as usize
    }
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if self.owner.is_failed() || self.read.lease().is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !self.read.context_matches(c) || !std::ptr::eq(self.owner.context, c) {
            return Err(Error::ContextMismatch);
        }
        Ok(())
    }
    pub(crate) fn kv_spans(&self, c: &Context<'_>) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        self.validate(c)?;
        let kv = self.owner.widths().kv * 4;
        Ok((arena_span(&self.read, "Kc", kv)?, arena_span(&self.read, "Vc", kv)?))
    }
    pub(crate) fn attention_spans(
        &self,
        c: &Context<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        self.validate(c)?;
        let b = self.owner.steps.as_ref().ok_or(Error::ContextPoisoned)?;
        let attended = self.owner.widths().attended * 4;
        Ok((
            arena_span(&self.read, "q", attended)?,
            arena_span(&self.read, "sel_ids", CAP * 4)?,
            b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, self.rows() * 16)?,
            arena_span(&self.read, "attn", attended)?,
        ))
    }
    pub(crate) fn kv_stage_spans(&self, c: &Context<'_>) -> Result<[ffi::BufferHandle; 4]> {
        self.validate(c)?;
        kv_stage_spans_of((c.serving_geometry(), c.dims()), &self.read, self.rows())
    }
}
/// The four KV stage spans of a read lease for `rows` rows (the arena's `kv_k_q`, `kv_v_q`, `kv_k_scale`,
/// `kv_v_scale`), each checked against the layer's working spans. The stage is the same four arena spans for every QSA
/// layer of a chunk, so they are known before the layer's indexer runs.
pub(crate) fn kv_stage_spans_of(
    (geometry, dims): (QsaGeometry, Dims),
    read: &OriginalDeviceGrRead<'_, '_, '_>,
    rows: usize,
) -> Result<[ffi::BufferHandle; 4]> {
    let mut spans = Vec::new();
    spans.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
    let runs = geometry.stage_runs().map_err(|_| Error::InvalidSize)?;
    for (name, bytes) in [("kv_k_q", runs[0]), ("kv_v_q", runs[1]), ("kv_k_scale", runs[2]), ("kv_v_scale", runs[3])] {
        let (h, n) = read.lease().span(PrefillPhase::Common, name)?;
        if n != bytes {
            return Err(Error::InvalidQwenShape);
        }
        h.validate_projection_extent(n, 256)?;
        for (old, size) in &spans {
            if h.overlaps(n, *old, *size) {
                return Err(Error::OutputAliasesInput);
            }
        }
        stage_clear_of_working(read, rows, (h, n), QsaWidths::of(dims))?;
        spans.push((h, n));
    }
    Ok([spans[0].0, spans[1].0, spans[2].0, spans[3].0])
}
/// A KV stage span must not overlap the working spans of the chunk.
fn stage_clear_of_working(
    read: &OriginalDeviceGrRead<'_, '_, '_>,
    rows: usize,
    (h, n): (ffi::BufferHandle, usize),
    m: QsaWidths,
) -> Result<()> {
    for (q, nq) in [
        (arena_span(read, "Kc", m.kv * 4)?, rows * m.kv * 4),
        (arena_span(read, "Vc", m.kv * 4)?, rows * m.kv * 4),
        (arena_span(read, "q", m.attended * 4)?, rows * m.attended * 4),
        (arena_span(read, "sel_ids", CAP * 4)?, rows * CAP * 4),
        (arena_span(read, "attn", m.attended * 4)?, rows * m.attended * 4),
        (common(read, S::Block, m.n * 4)?, rows * m.n * 4),
    ] {
        if h.overlaps(n, q, nq) {
            return Err(Error::OutputAliasesInput);
        }
    }
    Ok(())
}
