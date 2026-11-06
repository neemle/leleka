//! Moved out of the parent module by STRA-338: impl OriginalQsaPromptDevice, impl OriginalQsaResidentSelection, fn kv_stage_spans_of.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_resident<'lease, 'index, 'weights, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        resident: &'index mut OriginalQsaResidentIndex<'ctx>,
        prior: &OriginalQsaIndexCheckpoint<'ctx>,
        weights: OriginalQsaPromptWeights<'weights, 'ctx>,
    ) -> Result<OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>> {
        resident.validate_checkpoint(prior)?;
        if resident.in_flight
            || resident.unpublished
            || resident.next_position() != prior.next_position()
            || !std::ptr::eq(resident.context, self.context)
        {
            return Err(Error::InvalidQwenShape);
        }
        let p = prior.next_position();
        let p0 = u32::try_from(p).map_err(|_| Error::InvalidQwenShape)?;
        let t = read.rows();
        if t == 0 || t > self.capacity {
            return Err(Error::InvalidQwenShape);
        }
        if p.checked_add(t).is_none_or(|end| end > crate::serving_context::geometry().cells()) {
            return Err(Error::InvalidQwenShape);
        }
        let needed = (t * 512).checked_add(2564 + RESERVE).ok_or(Error::BudgetExceeded)?;
        if self.context.allocated_bytes().checked_add(needed).is_none_or(|x| x > self.context.budget_bytes())
            || self.context.memory_info()?.0 < needed
        {
            return Err(Error::BudgetExceeded);
        }
        let start = resident.checkpoint(ws)?;
        let raw_rows = self.context.allocate(t * 512)?;
        let (w, gamma) = self.admit(&read, &weights, ws)?;
        let half = common(&read, S::MixedHalf, 5120)?;
        let high = common(&read, S::MixedHigh, 5120)?;
        let timed = crate::command_profile::enabled();
        let mut mark = std::time::Instant::now();
        for (i, name, n) in [(0, "Kc", 512), (1, "Vc", 512), (2, "Qf", 12288), (3, "idx_raw", 128), (4, "q_idx", 512)] {
            self.project(
                &read,
                ws,
                w[i],
                if i < 3 { Some(weights.kinds[i]) } else { None },
                n,
                2560,
                if i < 3 { half } else { high },
                arena_span(&read, name, n * 4)?,
            )?;
            if timed {
                crate::command_profile::add(
                    "qsa",
                    i + 1,
                    ["proj K", "proj V", "proj Q", "proj idxK", "proj idxQ"][i],
                    mark.elapsed(),
                );
                mark = std::time::Instant::now();
            }
        }
        let steps = self
            .own(self.steps.as_ref().ok_or(Error::ContextPoisoned)?, self.capacity * 16, 4)?
            .checked_subspan(self.capacity * 16, 0, t * 16)?;
        let out = [
            arena_span(&read, "Kc", 2048)?,
            arena_span(&read, "Vc", 2048)?,
            arena_span(&read, "q", 24576)?,
            arena_span(&read, "sel_ids", CAP * 4)?,
            steps,
        ];
        let raw = arena_span(&read, "idx_raw", 512)?;
        let qfull = arena_span(&read, "Qf", 49152)?;
        let iq = arena_span(&read, "q_idx", 2048)?;
        let index = self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        resident.in_flight = true;
        resident.unpublished = true;
        let operation =
            resident.placed(index, |w| w.run_resident_arena(p0, t as u32, raw, qfull, iq, gamma, out, ws, false));
        if timed {
            crate::command_profile::add("qsa", 6, "index+norm+rope run", mark.elapsed());
            mark = std::time::Instant::now();
        }
        if let Err(primary) = operation {
            let cleanup = resident.restore_private(ws, &start);
            if cleanup.is_ok() {
                resident.in_flight = false;
            }
            if self.context.is_poisoned() {
                std::mem::forget(raw_rows)
            } else {
                drop(raw_rows)
            }
            return combine(Err(primary), cleanup);
        }
        let retained = raw_rows.handle.ok_or(Error::ContextPoisoned)?;
        if let Err(primary) = resident.copy_ranges(ws, &[(raw, retained, t * 512)]) {
            let cleanup = resident.restore_private(ws, &start);
            if cleanup.is_ok() {
                resident.in_flight = false;
            }
            if self.context.is_poisoned() {
                std::mem::forget(raw_rows)
            } else {
                drop(raw_rows)
            }
            return combine(Err(primary), cleanup);
        }
        if timed {
            crate::command_profile::add("qsa", 7, "copy raw rows", mark.elapsed());
        }
        resident.provisional_end(p + t);
        let batch =
            OriginalQsaIndexBatch { owner: resident, start, raw: Some(raw_rows), gamma: weights.norms[3], rows: t };
        Ok(OriginalQsaResidentSelection { owner: self, read, p0, batch })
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
        Ok((arena_span(&self.read, "Kc", 2048)?, arena_span(&self.read, "Vc", 2048)?))
    }
    pub(crate) fn attention_spans(
        &self,
        c: &Context<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        self.validate(c)?;
        let b = self.owner.steps.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok((
            arena_span(&self.read, "q", 24576)?,
            arena_span(&self.read, "sel_ids", CAP * 4)?,
            b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, self.rows() * 16)?,
            arena_span(&self.read, "attn", 24576)?,
        ))
    }
    pub(crate) fn kv_stage_spans(&self, c: &Context<'_>) -> Result<[ffi::BufferHandle; 4]> {
        self.validate(c)?;
        kv_stage_spans_of(&self.read, self.rows())
    }
}
/// The four KV stage spans of a read lease for `rows` rows (the arena's `kv_k_q`, `kv_v_q`, `kv_k_scale`, `kv_v_scale`), each checked against the layer's
/// working spans. The stage is the same four arena spans for every QSA layer of a chunk, so they are known before the layer's indexer runs.
pub(crate) fn kv_stage_spans_of(
    read: &OriginalDeviceGrRead<'_, '_, '_>,
    rows: usize,
) -> Result<[ffi::BufferHandle; 4]> {
    {
        let mut spans = Vec::new();
        spans.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
        let runs = crate::serving_context::geometry().stage_runs().map_err(|_| Error::InvalidSize)?;
        for (name, bytes) in
            [("kv_k_q", runs[0]), ("kv_v_q", runs[1]), ("kv_k_scale", runs[2]), ("kv_v_scale", runs[3])]
        {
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
            for (q, nq) in [
                (arena_span(read, "Kc", 2048)?, rows * 2048),
                (arena_span(read, "Vc", 2048)?, rows * 2048),
                (arena_span(read, "q", 24576)?, rows * 24576),
                (arena_span(read, "sel_ids", CAP * 4)?, rows * CAP * 4),
                (arena_span(read, "attn", 24576)?, rows * 24576),
                (common(read, S::Block, 10240)?, rows * 10240),
            ] {
                if h.overlaps(n, q, nq) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            spans.push((h, n));
        }
        Ok([spans[0].0, spans[1].0, spans[2].0, spans[3].0])
    }
}
