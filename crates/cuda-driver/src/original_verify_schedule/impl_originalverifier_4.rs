//! Moved out of the parent module by STRA-338: impl OriginalVerifier (4), impl Drop_for_OriginalVerifier.

#[allow(unused_imports)]
use super::*;

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx, R> {
    pub(super) fn read_logit_rows(
        &self,
        logits: &DeviceBuffer<'ctx>,
        first_row: usize,
        rows: usize,
        vocabulary: usize,
    ) -> Result<Vec<f32>> {
        let context = self.bank()?.physical.context;
        let bytes_len = rows.checked_mul(vocabulary).and_then(|n| n.checked_mul(4)).ok_or(Error::InvalidSize)?;
        let span = handle(logits)?.checked_subspan(logits.len(), first_row * vocabulary * 4, bytes_len)?;
        let mut bytes = zero(bytes_len)?;
        let guard = context.enter()?;
        let copy = context.driver.api.copy_to(span, &mut bytes);
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            poison(context);
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!());
        }
        combine(combine(copy, sync), pop)?;
        let mut values = Vec::new();
        values.try_reserve_exact(rows * vocabulary).map_err(|_| Error::HostAllocation)?;
        values.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        Ok(values)
    }
    /// `Verifier::copy_logits`: row `t` of the last completed window's head logits, `vocabulary` floats.
    pub fn copy_logits(&self, t: usize, host: &mut [f32]) -> Result<()> {
        self.with_completed_logits(|logits, rows, vocabulary, _| {
            if t >= rows || host.len() != vocabulary {
                return Err(Error::InvalidQwenShape);
            }
            host.copy_from_slice(&self.read_logit_rows(logits, t, 1, vocabulary)?);
            Ok(())
        })
    }
    /// `Verifier::window_logprobs` with `STRATA_LOGPOS_TOPK` from the environment: one line per row of
    /// the last completed window. `targets[t]` is the token at `first_position + t + 1`.
    pub fn window_logprobs(&self, targets: &[i32], extra_id: i32, out: &mut dyn Write) -> Result<()> {
        self.window_logprobs_topk(targets, extra_id, logpos_topk_from_environment(), out)
    }
    pub fn window_logprobs_topk(&self, targets: &[i32], extra_id: i32, topk: usize, out: &mut dyn Write) -> Result<()> {
        self.with_completed_logits(|logits, rows, vocabulary, first| {
            if targets.is_empty() || targets.len() > rows {
                return Err(Error::InvalidQwenShape);
            }
            let values = self.read_logit_rows(logits, 0, targets.len(), vocabulary)?;
            write_window_logprobs(out, &values, vocabulary, targets, first as i64, extra_id, topk)
                .map_err(|_| Error::InvalidDriverValue("window_logprobs output"))
        })
    }
    /// Bring-up diagnostic: the final residual R (`hc*n` f32 per row, all rows) of the last completed window and its first
    /// position. Read-only; same completion guard as the logits readers.
    pub fn window_residual_rows(&self) -> Result<(usize, usize, Vec<f32>)> {
        self.require_completed_window()?;
        let bank = self.bank()?;
        let t = bank.last_t;
        let g = bank.geometry();
        let bytes_len = t
            .checked_mul(g.hc)
            .and_then(|n| n.checked_mul(g.n))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::InvalidSize)?;
        let s = bank.physical.layout.span("R")?;
        let b = bank.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        let span = handle(b)?.checked_subspan(b.len(), s.offset, bytes_len)?;
        let context = bank.physical.context;
        let mut bytes = zero(bytes_len)?;
        let guard = context.enter()?;
        let copy = context.driver.api.copy_to(span, &mut bytes);
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            poison(context);
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!());
        }
        combine(combine(copy, sync), pop)?;
        let mut values = Vec::new();
        values.try_reserve_exact(bytes_len / 4).map_err(|_| Error::HostAllocation)?;
        values.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        Ok((t, bank.last_position, values))
    }
    /// Bring-up diagnostic: the `dbg_ladder` frames (96 x rows x hc*n f32, frame = 2*layer + half) of the last completed window,
    /// `None` when the region was not laid out (LELEKA_TRACE_LADDER unset at bank creation).
    pub fn window_ladder_rows(&self) -> Result<Option<Vec<f32>>> {
        self.require_completed_window()?;
        let bank = self.bank()?;
        let t = bank.last_t;
        let g = bank.geometry();
        let row = g.hc * g.n;
        let Ok(s) = bank.physical.layout.span("dbg_ladder") else { return Ok(None) };
        let b = bank.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        let total = 96 * g.max_t * row * 4;
        let span = handle(b)?.checked_subspan(b.len(), s.offset, total)?;
        let context = bank.physical.context;
        let mut bytes = zero(total)?;
        let guard = context.enter()?;
        let copy = context.driver.api.copy_to(span, &mut bytes);
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            poison(context);
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!());
        }
        combine(combine(copy, sync), pop)?;
        let mut values = Vec::new();
        values.try_reserve_exact(96 * t * row).map_err(|_| Error::HostAllocation)?;
        for frame in 0..96 {
            let at = frame * g.max_t * row * 4;
            values.extend(bytes[at..at + t * row * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        }
        Ok(Some(values))
    }
    pub fn windows(&self) -> u64 {
        self.windows
    }
    pub(super) fn abort_gpu_waits(&mut self) -> Result<()> {
        self.released = true;
        if let Some(r) = &self.registration {
            r.mark_released()
        }
        let mut result = self.bank.as_mut().map_or(Ok(()), OriginalVerifyBank::release_gpu_waits);
        let start = Instant::now();
        // Original #267 bounded release: no blocking wait on a spin kernel forever.
        for s in [self.compute.as_ref(), self.copy.as_ref()].into_iter().flatten() {
            result = self.drain_bounded(s, start, result);
        }
        if result.is_ok() {
            for graph in self.window.iter_mut().filter_map(Option::as_mut) {
                result = combine(result, graph.verifier_abandon_after_drain());
            }
            if let Some(graph) = self.commit.as_mut() {
                result = combine(result, graph.verifier_abandon_after_drain());
            }
        }
        self.active = false;
        self.commit_pending = false;
        result
    }
    /// Polls one stream until idle; a stuck stream poisons the context after 5 s, a query error ends the wait.
    fn drain_bounded(&self, s: &OriginalGpuStream<'ctx>, start: Instant, mut result: Result<()>) -> Result<()> {
        loop {
            match s.query() {
                Ok(true) => break,
                Ok(false) => {
                    if start.elapsed() > Duration::from_millis(5000) {
                        if let Some(bank) = &self.bank {
                            poison(bank.physical.context)
                        }
                        result = combine(result, Err(Error::InvalidDriverValue("Verifier release timeout")));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(error) => {
                    result = combine(result, Err(error));
                    break;
                }
            }
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result =
            if self.active || self.failed || self.window_ready { self.abort_gpu_waits() } else { self.wait_commit() };
        for graph in self.window.iter_mut().filter_map(Option::take).chain(self.commit.take()) {
            result = combine(result, graph.close())
        }
        if let Some(e) = self.event.take() {
            result = combine(result, e.close())
        }
        if let Some(s) = self.compute.take() {
            result = combine(result, s.close())
        }
        if let Some(s) = self.copy.take() {
            result = combine(result, s.close())
        }
        self.registration = None;
        if let Some(b) = self.bank.take() {
            result = combine(result, b.close())
        }
        result
    }
}
impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> Drop
    for OriginalVerifier<'ctx, R>
{
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
