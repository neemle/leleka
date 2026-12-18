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

/// What closing owes the device work of a verifier. `Abandon` releases the waits and destroys the graphs: the last
/// resort for a verifier that failed or is mid-window, and the only leg that can poison a healthy context.
/// `TakeWindow` first takes back a completed window nothing was committed for, exactly as the serve loop takes it
/// back between rounds, and closes normally afterwards (STRA-507).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Close {
    Abandon,
    TakeWindow,
    WaitCommit,
}

fn close_step(active: bool, failed: bool, released: bool, window_ready: bool) -> Close {
    if active || failed {
        Close::Abandon
    } else if window_ready && !released {
        Close::TakeWindow
    } else if window_ready {
        // the watchdog released this verifier while its window ran: nothing can take that window back any more
        Close::Abandon
    } else {
        Close::WaitCommit
    }
}

/// The bounded release budget (Original #267): never a blocking wait on a spin kernel forever.
const DRAIN_BUDGET: Duration = Duration::from_millis(5000);

/// What the bounded drain decides once `elapsed` has passed with the stream still busy: `None` keeps polling,
/// `Some(reason)` gives up. Giving up is what poisons the context, so this is the reason of the poison line the
/// operator sees (STRA-507).
fn drain_gave_up(elapsed: Duration) -> Option<&'static str> {
    (elapsed > DRAIN_BUDGET).then_some("the bounded 5 s drain found a stream that never idled")
}

/// What a verifier still holds when it is abandoned or closed: enough to tell "nothing was outstanding" from "a
/// window nothing was ever committed for". Never any request content.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Outstanding {
    window_ready: bool,
    commit_pending: bool,
    active: bool,
    failed: bool,
    released: bool,
    windows_run: u64,
    commits_done: u64,
    graphs_in_flight: usize,
}

impl Outstanding {
    /// The same fields the operator reads in the log.
    pub(super) fn text(&self) -> String {
        let bit = |b: bool| if b { "true" } else { "false" };
        let Self {
            window_ready,
            commit_pending,
            active,
            failed,
            released,
            windows_run,
            commits_done,
            graphs_in_flight,
        } = *self;
        format!(
            "window_ready={} commit_pending={} active={} failed={} released={} windows_run={} commits_done={} \
             graphs_in_flight={}",
            bit(window_ready),
            bit(commit_pending),
            bit(active),
            bit(failed),
            bit(released),
            windows_run,
            commits_done,
            graphs_in_flight
        )
    }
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
    /// `Verifier::window_logprobs` with `LELEKA_LOGPOS_TOPK` from the environment: one line per row of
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
    /// What the verifier holds right now, for the abandon and poison lines.
    pub(super) fn outstanding(&self) -> Outstanding {
        Outstanding {
            window_ready: self.window_ready,
            commit_pending: self.commit_pending,
            active: self.active,
            failed: self.failed,
            released: self.is_released(),
            windows_run: self.windows,
            commits_done: self.commits,
            graphs_in_flight: self
                .window
                .iter()
                .flatten()
                .chain(self.commit.iter())
                .filter(|g| !g.verifier_is_idle())
                .count(),
        }
    }
    /// Release every wait and abandon the graphs of a verifier that cannot finish its work normally. STRA-507: this
    /// is the leg that destroys the graph execs and, when a stream does not idle, poisons the context, so it says
    /// which phase took it, why, and what was still outstanding when it did.
    pub(super) fn abort_gpu_waits(&mut self, phase: &'static str, reason: &'static str) -> Result<()> {
        eprintln!(
            "leleka-serve verifier abandon: phase={phase} reason={reason} outstanding={}",
            self.outstanding().text()
        );
        self.released = true;
        if let Some(r) = &self.registration {
            r.mark_released()
        }
        let mut result = self.bank.as_mut().map_or(Ok(()), OriginalVerifyBank::release_gpu_waits);
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let start = Instant::now();
        // Original #267 bounded release: no blocking wait on a spin kernel forever.
        for s in [self.compute.as_ref(), self.copy.as_ref()].into_iter().flatten() {
            result = self.drain_bounded(s, start, result, phase);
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
    fn drain_bounded(
        &self,
        s: &OriginalGpuStream<'ctx>,
        start: Instant,
        mut result: Result<()>,
        phase: &'static str,
    ) -> Result<()> {
        loop {
            match s.query() {
                Ok(true) => break,
                Ok(false) => {
                    if let Some(reason) = drain_gave_up(start.elapsed()) {
                        // The last resort, and the reason every later CUDA call in the process then refuses: say so,
                        // with the phase that was waiting and what the verifier still held when the drain gave up.
                        if let Some(bank) = &self.bank {
                            bank.physical.context.poison_because(reason, phase, &self.outstanding().text())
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
        let mut result = match close_step(self.active, self.failed, self.is_released(), self.window_ready) {
            Close::Abandon => {
                self.abort_gpu_waits("verifier.close", "the close found the verifier mid-window or failed")
            }
            // A completed window nothing was committed for is taken back before the close, the way the serve loop
            // takes it back between rounds; abandoning it instead is what poisoned a healthy context (STRA-507).
            Close::TakeWindow => match self.discard_window() {
                Ok(()) => self.wait_commit(),
                // a failed take-back released the waits itself, and printed the abandon line with its reason
                Err(lost) => Err(lost),
            },
            Close::WaitCommit => self.wait_commit(),
        };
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

#[cfg(test)]
mod close_tests {
    use super::{Close, Duration, Outstanding, close_step, drain_gave_up};

    // STRA-507: a cancelled round left its completed window outstanding, so the close abandoned the graphs and the
    // bounded drain poisoned the context. A healthy verifier is closed by taking the window back first.
    #[test]
    fn a_healthy_verifier_with_an_uncommitted_window_is_closed_by_taking_it_back() {
        assert_eq!(close_step(false, false, false, true), Close::TakeWindow);
        // the uncancelled request closes with nothing outstanding: the same calls as before, in the same order
        assert_eq!(close_step(false, false, false, false), Close::WaitCommit);
        // mid-window or failed is still abandoned: that is the last resort, and it is the leg that can poison
        assert_eq!(close_step(true, false, false, false), Close::Abandon);
        assert_eq!(close_step(false, true, false, true), Close::Abandon);
        assert_eq!(close_step(true, true, true, true), Close::Abandon);
        // a window the watchdog already released cannot be taken back; the close is as it was before STRA-507
        assert_eq!(close_step(false, false, true, true), Close::Abandon);
        assert_eq!(close_step(false, false, true, false), Close::WaitCommit);
    }

    #[test]
    fn the_outstanding_state_names_the_window_the_commit_and_the_graphs_in_flight() {
        let text = Outstanding {
            window_ready: true,
            commit_pending: false,
            active: false,
            failed: false,
            released: false,
            windows_run: 12,
            commits_done: 11,
            graphs_in_flight: 2,
        }
        .text();
        assert!(text.contains("window_ready=true"), "{text}");
        assert!(text.contains("commit_pending=false"), "{text}");
        assert!(text.contains("windows_run=12 commits_done=11"), "{text}");
        assert!(text.ends_with("graphs_in_flight=2"), "{text}");
    }

    // STRA-507: the bounded drain stays as the last resort for a context that is really stuck, and the reason it
    // gives up is the reason the poison line carries. The 5 s of wall clock itself needs a card; the decision and the
    // line it ends in do not.
    #[test]
    fn a_stuck_drain_gives_up_and_that_is_the_reason_of_the_poison_line() {
        assert_eq!(drain_gave_up(Duration::from_millis(4_999)), None, "a slow stream is still polled");
        let reason = drain_gave_up(Duration::from_millis(5_001)).expect("a stream that never idles gives up");
        let outstanding = Outstanding {
            window_ready: true,
            commit_pending: false,
            active: false,
            failed: false,
            released: false,
            windows_run: 3,
            commits_done: 2,
            graphs_in_flight: 1,
        }
        .text();
        let line = crate::bringup_trace_enabled::poison_line(
            reason,
            "verifier.close",
            "crates/cuda-driver/src/original_verify/schedule/verifier_logits_diagnostics_close.rs:270",
            &outstanding,
        );
        assert!(line.starts_with("leleka-serve context poison: "), "{line}");
        assert!(line.contains("reason=the bounded 5 s drain found a stream that never idled"), "{line}");
        assert!(line.contains("phase=verifier.close"), "{line}");
        assert!(line.ends_with(&format!("outstanding={outstanding}")), "{line}");
        // and the reason really does end in the poison: the flag flips, so every later CUDA call refuses
        let cell = crate::PoisonCell::new(false);
        cell.poison_at(reason, "verifier.close", &outstanding, std::panic::Location::caller());
        assert!(cell.get(), "the drain that gave up leaves the context poisoned");
    }
}
