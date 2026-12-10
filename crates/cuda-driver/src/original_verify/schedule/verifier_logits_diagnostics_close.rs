//! Read-back side of OriginalVerifier: logits and logprob rows, bring-up residual and ladder dumps, the bounded
//! stream drain that aborts GPU waits, and the close and Drop teardown.

use super::{
    Context, DeviceBuffer, Duration, Error, Instant, LogitRows, LogprobReadout, OriginalGpuStream,
    OriginalNativeHeadGraphResources, OriginalVerifier, OriginalVerifyBank, OriginalVerifyGraphResources, Result,
    Write, combine, handle, logpos_topk_from_environment, poison, transport, write_window_logprobs, zero,
};

/// The device range `[offset, offset + bytes)` of the bank's arena.
fn arena_span(bank: &OriginalVerifyBank<'_>, offset: usize, bytes: usize) -> Result<crate::ffi::BufferHandle> {
    let b = bank.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
    handle(b)?.checked_subspan(b.len(), offset, bytes)
}

/// Copies the device range `span` (`len` bytes) to the host and drains the stream; a failed transfer poisons the
/// context and leaks the host buffer, which the device may still write.
fn read_device_bytes(context: &Context<'_>, span: crate::ffi::BufferHandle, len: usize) -> Result<Vec<u8>> {
    let mut bytes = zero(len)?;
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
    Ok(bytes)
}

/// `count` little endian f32 values out of `bytes`.
fn decode_f32s(bytes: &[u8], count: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    Ok(values)
}

/// The first `t` rows of each of the 96 ladder frames of `bytes`; `shape` is `(t, max_t, row)`.
fn decode_ladder_frames(bytes: &[u8], (t, max_t, row): (usize, usize, usize)) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(96 * t * row).map_err(|_| Error::HostAllocation)?;
    for frame in 0..96 {
        let at = frame * max_t * row * 4;
        values.extend(bytes[at..at + t * row * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    }
    Ok(values)
}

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
        let bytes = read_device_bytes(context, span, bytes_len)?;
        decode_f32s(&bytes, rows * vocabulary)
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
    pub fn window_logprobs(&self, targets: &[i32], extra_id: i32, out: &mut (impl Write + ?Sized)) -> Result<()> {
        self.window_logprobs_topk(targets, extra_id, logpos_topk_from_environment(), out)
    }
    pub fn window_logprobs_topk(
        &self,
        targets: &[i32],
        extra_id: i32,
        topk: usize,
        out: &mut (impl Write + ?Sized),
    ) -> Result<()> {
        self.with_completed_logits(|logits, rows, vocabulary, first| {
            if targets.is_empty() || targets.len() > rows {
                return Err(Error::InvalidQwenShape);
            }
            let values = self.read_logit_rows(logits, 0, targets.len(), vocabulary)?;
            write_window_logprobs(
                out,
                LogitRows { values: &values, vocabulary },
                targets,
                first as i64,
                LogprobReadout { extra_id, topk },
            )
            .map_err(|_| Error::InvalidDriverValue("window_logprobs output"))
        })
    }
    /// Bring-up diagnostic: the final residual R (`hc*n` f32 per row, all rows) of the last completed window and its
    /// first position. Read-only; same completion guard as the logits readers.
    pub fn window_residual_rows(&self) -> Result<(usize, usize, Vec<f32>)> {
        self.require_completed_window()?;
        let bank = self.bank()?;
        let t = bank.staged.t;
        let g = bank.geometry();
        let bytes_len =
            [t, g.hc, g.n, 4].iter().try_fold(1usize, |n, &x| n.checked_mul(x)).ok_or(Error::InvalidSize)?;
        let s = bank.physical.layout.span("R")?;
        let span = arena_span(bank, s.offset, bytes_len)?;
        let bytes = read_device_bytes(bank.physical.context, span, bytes_len)?;
        Ok((t, bank.staged.position, decode_f32s(&bytes, bytes_len / 4)?))
    }
    /// Bring-up diagnostic: the first `bytes` of the arena span `name` as the last completed window left it (the
    /// buffers of the last layer: `mixed`, `ids`, `w`, `shared`, `parts`, `bo`). Read-only; the same completion guard.
    pub fn window_arena_bytes(&self, name: &str, bytes: usize) -> Result<Vec<u8>> {
        self.require_completed_window()?;
        let bank = self.bank()?;
        let s = bank.physical.layout.span(name)?;
        if bytes > s.bytes {
            return Err(Error::InvalidSize);
        }
        let span = arena_span(bank, s.offset, bytes)?;
        read_device_bytes(bank.physical.context, span, bytes)
    }
    /// Bring-up diagnostic: the `dbg_ladder` frames (96 x rows x hc*n f32, frame = 2*layer + half) of the last
    /// completed window, `None` when the region was not laid out (LELEKA_TRACE_LADDER unset at bank creation).
    pub fn window_ladder_rows(&self) -> Result<Option<Vec<f32>>> {
        self.require_completed_window()?;
        let bank = self.bank()?;
        let t = bank.staged.t;
        let g = bank.geometry();
        let row = g.hc * g.n;
        let Ok(s) = bank.physical.layout.span("dbg_ladder") else { return Ok(None) };
        let total = 96 * g.max_t * row * 4;
        let span = arena_span(bank, s.offset, total)?;
        let bytes = read_device_bytes(bank.physical.context, span, total)?;
        decode_ladder_frames(&bytes, (t, g.max_t, row)).map(Some)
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
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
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
