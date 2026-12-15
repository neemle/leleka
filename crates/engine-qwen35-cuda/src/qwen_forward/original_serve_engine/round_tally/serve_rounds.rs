//! The round loop of a served request (`serve_rounds`, `serve_round`: verify and commit, emit, finish) and the
//! timing wrappers that trace each port call under the bring-up trace (`TracePort`, `tr_port`).
//! A failed emit still finishes its round (drain and join) before the error is reported.

#[cfg(test)]
use super::FirstDraftSeed;
use super::{
    CommittedWindow, DraftCompletion, DraftLimits, OriginalServePort, OriginalSpecController, OriginalSpecEngine,
    Result, RoundTally, ServeStop, SpecError, TracePort,
};

pub(super) fn serve_rounds<E: OriginalSpecEngine>(
    controller: &mut OriginalSpecController,
    engine: &mut E,
    tally: &mut RoundTally,
    (emit, cancel, clock_ms): (
        &mut impl FnMut(&[i32]) -> Result<()>,
        &mut impl FnMut() -> bool,
        &mut impl FnMut() -> f64,
    ),
) -> std::result::Result<(), SpecError> {
    while !controller.finished() {
        if !serve_round(controller, engine, tally, (&mut *emit, &mut *cancel, &mut *clock_ms))? {
            break;
        }
    }
    Ok(())
}
/// One verify/commit/emit/finish round; `false` when the controller had no round to run.
pub(super) fn serve_round<E: OriginalSpecEngine>(
    controller: &mut OriginalSpecController,
    engine: &mut E,
    tally: &mut RoundTally,
    (emit, cancel, clock_ms): (
        &mut impl FnMut(&[i32]) -> Result<()>,
        &mut impl FnMut() -> bool,
        &mut impl FnMut() -> f64,
    ),
) -> std::result::Result<bool, SpecError> {
    let started = clock_ms();
    let vc_span = super::super::super::original_serve_profile::span("round.verify_commit");
    let Some(round) = controller.verify_commit(engine, &mut *cancel)? else { return Ok(false) };
    drop(vc_span);
    let emit_span = super::super::super::original_serve_profile::span("round.emit");
    let emitted = emit(round.tokens());
    drop(emit_span);
    tally.produced += round.tokens().len();
    tally.rounds += 1;
    if round.stopped_on_eos() {
        tally.stop = Some(ServeStop::Eos);
    }
    // A failed emit still finishes the round (drain + join) before reporting.
    let fr_span = super::super::super::original_serve_profile::span("round.finish");
    let finished = controller.finish_round(engine, round, || clock_ms() - started, &mut *cancel);
    drop(fr_span);
    emitted?;
    finished?;
    Ok(true)
}
pub(in super::super) fn tr_port<T>(name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = std::time::Instant::now();
    let r = f();
    if crate::bringup_trace_enabled() {
        let state = match &r {
            Ok(_) => "ok".to_string(),
            Err(e) => format!("ERR {e:?}"),
        };
        eprintln!(
            "DBG[{:.0}s] port.{name} {:.3}ms -> {state}",
            crate::qwen_forward::original_serve_stack::dbg_el(),
            started.elapsed().as_secs_f64() * 1e3
        );
    }
    r
}
impl<P: OriginalServePort> OriginalServePort for TracePort<P> {
    type Window = P::Window;
    type Seed = P::Seed;
    type TargetCheckpoint = P::TargetCheckpoint;
    type DraftCheckpoint = P::DraftCheckpoint;
    type Adaptive = P::Adaptive;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        tr_port("validate_current", || self.0.validate_current(consumed, input, position))
    }
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> {
        tr_port("checkpoint_target", || self.0.checkpoint_target())
    }
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint> {
        tr_port("checkpoint_draft", || self.0.checkpoint_draft())
    }
    fn restore_target(&mut self, c: &Self::TargetCheckpoint) -> Result<()> {
        tr_port("restore_target", || self.0.restore_target(c))
    }
    fn restore_draft(&mut self, c: &Self::DraftCheckpoint) -> Result<()> {
        tr_port("restore_draft", || self.0.restore_draft(c))
    }
    fn apply_pending(&mut self) -> Result<()> {
        tr_port("apply_pending", || self.0.apply_pending())
    }
    fn run_window(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Self::Window> {
        crate::bringup_trace!(
            "DBG port.run_window position={position} inputs={inputs:?} consumed_len={}",
            consumed.len()
        );
        tr_port("run_window", || self.0.run_window(position, inputs, consumed))
    }
    fn validate_window(&self, window: &Self::Window, position: i64, inputs: &[i32]) -> Result<()> {
        tr_port("validate_window", || self.0.validate_window(window, position, inputs))
    }
    fn window_outputs<'a>(&self, window: &'a Self::Window) -> &'a [i32] {
        self.0.window_outputs(window)
    }
    fn commit_window(&mut self, window: &mut Self::Window, keep: usize) -> Result<()> {
        tr_port("commit_window", || self.0.commit_window(window, keep))
    }
    fn wait_commit(&mut self) -> Result<()> {
        tr_port("wait_commit", || self.0.wait_commit())
    }
    fn drain_window(&mut self, window: Self::Window) -> Result<()> {
        tr_port("drain_window", || self.0.drain_window(window))
    }
    fn discard_window(&mut self) -> Result<()> {
        tr_port("discard_window", || self.0.discard_window())
    }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::Adaptive> {
        tr_port("begin_adaptation", || self.0.begin_adaptation(next_round))
    }
    fn join_adaptation(&mut self, work: Self::Adaptive) -> Result<()> {
        tr_port("join_adaptation", || self.0.join_adaptation(work))
    }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        tr_port("stage_draft_history", || self.0.stage_draft_history(consumed, next))
    }
    fn draft_committed(
        &mut self,
        committed: CommittedWindow<'_, Self::Window>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        tr_port("draft_committed", || self.0.draft_committed(committed, limits, coupled))
    }
    fn drain_draft(&mut self) -> Result<()> {
        tr_port("drain_draft", || self.0.drain_draft())
    }
    #[cfg(test)]
    fn draft_first(
        &mut self,
        first: FirstDraftSeed<'_, Self::Seed>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        tr_port("draft_first", || self.0.draft_first(first, limits, coupled))
    }
    #[cfg(test)]
    fn drain_first(&mut self) -> Result<()> {
        tr_port("drain_first", || self.0.drain_first())
    }
}
