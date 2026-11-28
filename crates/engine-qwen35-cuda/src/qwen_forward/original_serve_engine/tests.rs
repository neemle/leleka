//! Test world of the serve engine: a scripted port (`Fake`) with an event log and a deterministic model, and the
//! helpers that drive a request through the engine and the controller. The scenarios sit in the submodules.

use super::super::original_spec_controller::{NanGuard, OriginalSpecController, SpecConfig, SpecError, SpecWindow};
use super::super::original_spec_draft::{DraftPreparation, DraftSampling, VerifiedWindow};
use super::{
    ADAPTIVE_DEFAULT, AdaptiveConfig, CommittedWindow, DraftCompletion, DraftLimits, Error, FirstDraftSeed,
    OriginalDraftEngine, OriginalFirstDraftEngine, OriginalServeEngine, OriginalServePort, OriginalServeSettings,
    OriginalSpecEngine, Rc, Result, ServeCallbacks, ServeOutcome, ServeStop, ServedWindow, SpeculativeRequest,
    TargetSeedRow, serve_request,
};
use std::cell::RefCell;

const VOCAB: u32 = 1000;
fn model(x: i32) -> i32 {
    (x * 5 + 1) % 997
}

#[derive(Default)]
struct World {
    /// committed target tokens (the session prefix), including the current input.
    committed: Vec<i32>,
    events: Vec<String>,
    commit_waits: usize,
    fail: Option<&'static str>,
    fail_restore: Option<&'static str>,
    /// tokens the "MTP" drafts: chain of the model, shifted by `skew` to force rejections
    skew: i32,
    sampler_cell: i64,
    /// the highest cell (+1) a verify window row or a draft touched
    max_end: i64,
}
struct Win {
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    position: i64,
}
struct Fake {
    w: Rc<RefCell<World>>,
    pending_commit: Option<usize>,
    pending_position: i64,
}
impl Fake {
    fn new(prompt: &[i32]) -> (Self, Rc<RefCell<World>>) {
        let w = Rc::new(RefCell::new(World { committed: prompt.to_vec(), ..Default::default() }));
        (Self { w: Rc::clone(&w), pending_commit: None, pending_position: 0 }, w)
    }
    fn log(&self, s: impl Into<String>) {
        self.w.borrow_mut().events.push(s.into());
    }
    fn fails(&self, what: &str) -> bool {
        self.w.borrow().fail == Some(what)
    }
}
impl OriginalServePort for Fake {
    type Window = Win;
    type Seed = i32;
    type TargetCheckpoint = (Vec<i32>, i64);
    type DraftCheckpoint = i64;
    type Adaptive = u64;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        let w = self.w.borrow();
        if w.committed.len() as i64 != position + 1
            || &w.committed[..consumed.len()] != consumed
            || w.committed[position as usize] != input
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> {
        if self.pending_commit.is_some() {
            return Err(Error::CudaExecution);
        }
        let w = self.w.borrow();
        Ok((w.committed.clone(), w.sampler_cell))
    }
    fn checkpoint_draft(&self) -> Result<i64> {
        self.log("ckpt-draft");
        Ok(self.w.borrow().committed.len() as i64)
    }
    fn restore_target(&mut self, c: &Self::TargetCheckpoint) -> Result<()> {
        self.log("restore-target");
        if self.w.borrow().fail_restore == Some("target") {
            return Err(Error::CudaExecution);
        }
        let mut w = self.w.borrow_mut();
        w.committed = c.0.clone();
        w.sampler_cell = c.1;
        Ok(())
    }
    fn restore_draft(&mut self, _: &i64) -> Result<()> {
        self.log("restore-draft");
        if self.w.borrow().fail_restore == Some("draft") {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    fn apply_pending(&mut self) -> Result<()> {
        self.log("apply-pending");
        Ok(())
    }
    fn run_window(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Win> {
        self.log(format!("run t={} consumed={}", inputs.len(), consumed.len()));
        if self.fails("run") {
            return Err(Error::CudaExecution);
        }
        // the window must see the committed branch (async commit already published)
        let outputs: Vec<i32> = inputs.iter().map(|&x| model(x)).collect();
        self.w.borrow_mut().sampler_cell = position + inputs.len() as i64;
        {
            let mut w = self.w.borrow_mut();
            w.max_end = w.max_end.max(position + inputs.len() as i64);
        }
        Ok(Win { inputs: inputs.to_vec(), outputs, position })
    }
    fn validate_window(&self, w: &Win, position: i64, inputs: &[i32]) -> Result<()> {
        if self.fails("validate") {
            return Err(Error::NonFinite);
        }
        if w.position != position || w.inputs != inputs {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn window_outputs<'a>(&self, w: &'a Win) -> &'a [i32] {
        if self.fails("short") { &w.outputs[..1] } else { &w.outputs }
    }
    fn commit_window(&mut self, w: &mut Win, keep: usize) -> Result<()> {
        self.log(format!("commit keep={keep}"));
        if self.fails("commit") {
            return Err(Error::CudaExecution);
        }
        self.pending_commit = Some(keep);
        self.pending_position = w.position;
        // the published prefix is visible only after wait_commit
        Ok(())
    }
    fn wait_commit(&mut self) -> Result<()> {
        if self.pending_commit.take().is_some() {
            self.log("wait-commit");
            self.w.borrow_mut().commit_waits += 1;
            if self.fails("wait") {
                return Err(Error::CudaExecution);
            }
        }
        Ok(())
    }
    fn drain_window(&mut self, _: Win) -> Result<()> {
        self.log("drain-window");
        if self.fails("drain") { Err(Error::CudaExecution) } else { Ok(()) }
    }
    fn discard_window(&mut self) -> Result<()> {
        self.log("discard-window");
        if self.fails("discard") { Err(Error::CudaExecution) } else { Ok(()) }
    }
    fn begin_adaptation(&mut self, r: u64) -> Result<u64> {
        self.log(format!("begin-adapt {r}"));
        if self.fails("begin") { Err(Error::CudaExecution) } else { Ok(r) }
    }
    fn join_adaptation(&mut self, r: u64) -> Result<()> {
        self.log(format!("join-adapt {r}"));
        if self.fails("join") { Err(Error::CudaExecution) } else { Ok(()) }
    }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        self.log(format!("history {} {next}", consumed.len()));
        Ok(())
    }
    fn draft_committed(
        &mut self,
        committed: CommittedWindow<'_, Win>,
        limits: DraftLimits,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        let CommittedWindow { window: w, position, accepted_row: a, outputs } = committed;
        let DraftLimits { max_drafts, min_p } = limits;
        self.log(format!("draft a={a}"));
        if self.fails("draft") {
            return Err(Error::CudaExecution);
        }
        let skew = self.w.borrow().skew;
        let mut ids = vec![(model(outputs[a]) + skew).rem_euclid(997)];
        let mut probs = vec![0.9f32];
        while ids.len() < max_drafts.max(1) && probs[ids.len() - 1] >= min_p {
            let last = *ids.last().unwrap();
            ids.push(model(last));
            probs.push(0.9);
        }
        let _ = w;
        {
            let mut wd = self.w.borrow_mut();
            wd.max_end = wd.max_end.max(position + a as i64 + ids.len() as i64);
        }
        Ok(DraftCompletion { ids, probabilities: probs, first_cell: position + a as i64, accepted_row: a })
    }
    fn drain_draft(&mut self) -> Result<()> {
        self.log("drain-draft");
        Ok(())
    }
    fn draft_first(
        &mut self,
        first: FirstDraftSeed<'_, i32>,
        limits: DraftLimits,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        let FirstDraftSeed { cell, token, .. } = first;
        let DraftLimits { max_drafts, min_p } = limits;
        self.log("draft-first");
        let mut ids = vec![model(token)];
        let mut probs = vec![0.9f32];
        while ids.len() < max_drafts.max(1) && probs[ids.len() - 1] >= min_p {
            let l = *ids.last().unwrap();
            ids.push(model(l));
            probs.push(0.9);
        }
        Ok(DraftCompletion { ids, probabilities: probs, first_cell: cell, accepted_row: 0 })
    }
    fn drain_first(&mut self) -> Result<()> {
        self.log("drain-first");
        Ok(())
    }
}

/// The window row a draft is seeded from, as the engine tests build it.
fn seed_row(row: usize, cell: i64, token: i32) -> TargetSeedRow {
    TargetSeedRow { row, cell, token }
}
fn engine(prompt: &[i32], max_t: usize) -> (OriginalServeEngine<Fake>, Rc<RefCell<World>>) {
    let (f, w) = Fake::new(prompt);
    (OriginalServeEngine::new(f, VOCAB, max_t, max_t - 1).unwrap(), w)
}
fn events(w: &Rc<RefCell<World>>) -> Vec<String> {
    w.borrow().events.clone()
}
fn idx(e: &[String], needle: &str) -> usize {
    e.iter().position(|s| s.starts_with(needle)).unwrap_or_else(|| panic!("missing {needle} in {e:?}"))
}
fn prompt() -> Vec<i32> {
    vec![11, model(11), model(model(11))]
}

/// Drive one window by hand the way the controller does (verify, commit).
fn verify_commit(
    e: &mut OriginalServeEngine<Fake>,
    p: i64,
    inputs: &[i32],
    consumed: &[i32],
    keep: usize,
) -> ServedWindow<Win> {
    e.apply_pending().unwrap();
    let mut v = e.verify(p, inputs, consumed).unwrap();
    e.commit_verified(&mut v, keep).unwrap();
    v
}

// ---- end to end: the real controller over this engine ----

fn run_request(skew: i32, max_t: usize, max_new: usize) -> (Vec<i32>, Vec<String>) {
    let p = prompt_long();
    let (f, w) = Fake::new(&p[..p.len() - 1]);
    // Fake's committed prefix tracks tokens through the current input
    w.borrow_mut().committed = p.clone();
    w.borrow_mut().skew = skew;
    let mut e = OriginalServeEngine::new(f, VOCAB, max_t, max_t - 1).unwrap();
    let mut c = OriginalSpecController::new(
        SpecConfig::new_trained(SpecWindow { max_t: max_t, mtp_max_t: 0 }, 4096, VOCAB, 0, false).unwrap(),
    )
    .unwrap();
    c.begin_request(&p, max_new, 0.0, &[]).unwrap();
    e.set_min_p(0.0).unwrap();
    let mut out = Vec::new();
    while !c.finished() {
        // the fake's committed list must follow what the controller commits
        let round = match c.verify_commit(&mut e, || false) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(err) => panic!("{err:?}"),
        };
        out.extend_from_slice(round.tokens());
        w.borrow_mut().committed.extend_from_slice(round.tokens());
        c.finish_round(&mut e, round, || 1.0, || false).unwrap();
    }
    c.finish_request(&mut e).unwrap();
    let ev = events(&w);
    (out, ev)
}
fn prompt_long() -> Vec<i32> {
    let mut v = vec![11];
    for i in 1..40 {
        v.push(model(v[i - 1]));
    }
    v
}

fn serve(
    p: &[i32],
    max_new: usize,
    eos: &[i32],
    cancel: impl FnMut() -> bool,
    fail_emit_after: Option<usize>,
) -> (std::result::Result<ServeOutcome, SpecError>, Vec<i32>, OriginalSpecController, OriginalServeEngine<Fake>) {
    let request = SpeculativeRequest { prompt: p, max_new, min_p: 0.0, eos };
    let (r, out, c, e, _) = serve_in(request, cancel, fail_emit_after, 4096);
    (r, out, c, e)
}
fn serve_in(
    request: SpeculativeRequest<'_>,
    mut cancel: impl FnMut() -> bool,
    fail_emit_after: Option<usize>,
    max_context: i64,
) -> ServedIn {
    let p = request.prompt;
    let (f, w) = Fake::new(p);
    let s = serve_settings(max_context);
    let mut e = OriginalServeEngine::new(f, VOCAB, s.max_t, s.max_t - 1).unwrap();
    let mut c = s.controller().unwrap();
    let mut out = Vec::new();
    let emit = recording_emit(&mut out, Rc::clone(&w), fail_emit_after);
    let callbacks = ServeCallbacks { emit, cancel: &mut cancel, clock_ms: || 0.0 };
    let r = serve_request(&mut c, &mut e, request, callbacks);
    (r, out, c, e, w)
}

type ServedIn = (
    std::result::Result<ServeOutcome, SpecError>,
    Vec<i32>,
    OriginalSpecController,
    OriginalServeEngine<Fake>,
    Rc<RefCell<World>>,
);

fn serve_settings(max_context: i64) -> OriginalServeSettings {
    OriginalServeSettings {
        max_t: 4,
        mtp_max_t: 0,
        max_context,
        serving_cells: 262_144,
        vocabulary: VOCAB,
        suffix_min_match: 0,
        coupled: false,
        adaptive: None,
        nan_guard: NanGuard::off(),
        trace_rounds: false,
        trace_stats: false,
        suffix_sparse_reset: true,
        request_min_p: None,
    }
}

fn recording_emit<'a>(
    out: &'a mut Vec<i32>,
    world: Rc<RefCell<World>>,
    fail_emit_after: Option<usize>,
) -> impl FnMut(&[i32]) -> Result<()> + 'a {
    move |t| {
        if fail_emit_after.is_some_and(|n| out.len() >= n) {
            return Err(Error::InputRead);
        }
        out.extend_from_slice(t);
        world.borrow_mut().committed.extend_from_slice(t);
        Ok(())
    }
}

mod constructor_validates_dimensions;
mod restore_attempts_do_not_depend;
