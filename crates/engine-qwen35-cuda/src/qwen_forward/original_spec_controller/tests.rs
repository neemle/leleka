//! Test world of the speculative controller: a scripted engine (`Fake`) with a deterministic model and fault trips,
//! and helpers that drive requests through the controller. The scenarios are submodules and the golden transcripts.

use super::super::original_spec_draft::{DraftPick, FirstSeedPoint, OriginalFirstDraftEngine, TargetSeedRow};
use super::{
    AdaptiveConfig, DraftPreparation, DraftSampling, Error, NanGuard, OriginalDraftEngine, OriginalSpecController,
    OriginalSpecEngine, Result, SpecConfig, SpecError, SpecWindow,
};

mod golden;

const VOCAB: u32 = 1000;
/// The fake target model: greedy continuation depends only on the last token.
fn next(x: i32) -> i32 {
    (x * 5 + 1) % 997
}
#[derive(Debug)]
struct Verif {
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    position: i64,
}
#[derive(Default)]
struct Fake {
    log: Vec<String>,
    committed: Vec<i32>,
    fail: Option<(&'static str, Error)>,
    bad_draft: Option<usize>,
    probs: Vec<f32>,
    drafted: usize,
    bad_output: Option<(usize, i32)>,
    /// the highest cell a window row or a draft touched (+1), and the chain lengths the controller asked for
    max_end: i64,
    plans: Vec<(usize, f32)>,
    /// how many times the named failure repeats (0 = once)
    fail_n: u32,
    /// every restore of the target fails (the checkpoint cannot be reached)
    fail_restore_target: bool,
    /// a window completed and nothing was committed for it yet: like the driver's `window_ready`, it refuses the next
    /// window until the commit or `discard_window` takes it back (the live stack answered `InvalidDimension`)
    open: bool,
}
impl Fake {
    fn new(prompt_prefix: &[i32]) -> Self {
        Self { committed: prompt_prefix.to_vec(), probs: vec![0.9; 8], ..Default::default() }
    }
    fn trip(&mut self, op: &'static str) -> Result<()> {
        self.log.push(op.to_string());
        if let Some((name, e)) = self.fail
            && name == op
        {
            if self.fail_n > 1 {
                self.fail_n -= 1;
            } else {
                self.fail = None;
            }
            return Err(e);
        }
        Ok(())
    }
    fn count(&self, op: &str) -> usize {
        self.log.iter().filter(|l| l.as_str() == op).count()
    }
    fn pick(&mut self, j: usize, token: i32) -> DraftPick {
        self.drafted += 1;
        let t = if self.bad_draft == Some(j) { token + 1 } else { token };
        DraftPick { token: t, probability: self.probs[j] }
    }
}
impl OriginalDraftEngine<Verif> for Fake {
    fn replay_target_kv(&mut self, v: &Verif, p: i64, outputs: &[i32]) -> Result<()> {
        self.trip("replay")?;
        assert_eq!(v.position, p);
        assert_eq!(v.outputs, outputs);
        Ok(())
    }
    fn set_draft_plan(&mut self, max_drafts: usize, min_p: f32) -> Result<()> {
        self.plans.push((max_drafts, min_p));
        Ok(())
    }
    fn full_target_seed(&mut self, v: &Verif, seed: TargetSeedRow, _coupled: bool) -> Result<DraftPick> {
        let TargetSeedRow { row, cell, token } = seed;
        self.trip("seed")?;
        assert_eq!(cell, v.position + row as i64);
        assert_eq!(token, v.outputs[row]);
        self.max_end = self.max_end.max(cell + 1);
        Ok(self.pick(0, next(token)))
    }
    fn full_chain_step(&mut self, cell: i64, j: usize, previous_token: i32, _coupled: bool) -> Result<DraftPick> {
        self.trip("chain")?;
        assert!(cell > 0);
        self.max_end = self.max_end.max(cell + 1);
        Ok(self.pick(j, next(previous_token)))
    }
    fn stage_coupled_history(&mut self, _: &[i32], _: i32) -> Result<()> {
        self.trip("stage_history")
    }
    fn drain_draft(&mut self) -> Result<()> {
        self.trip("drain_draft")
    }
}
impl OriginalSpecEngine for Fake {
    type Verified = Verif;
    type TargetCheckpoint = usize;
    type DraftCheckpoint = u8;
    type AdaptiveWork = u64;
    fn validate_current(&self, consumed: &[i32], _input: i32, position: i64) -> Result<()> {
        if consumed != self.committed.as_slice() || position != self.committed.len() as i64 {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn checkpoint_target(&self) -> Result<usize> {
        Ok(self.committed.len())
    }
    fn checkpoint_draft(&self) -> Result<u8> {
        Ok(7)
    }
    fn restore_target(&mut self, c: &usize) -> Result<()> {
        self.trip("restore_target")?;
        if self.fail_restore_target {
            return Err(Error::CudaExecution);
        }
        self.committed.truncate(*c);
        Ok(())
    }
    fn restore_draft(&mut self, c: &u8) -> Result<()> {
        assert_eq!(*c, 7);
        self.trip("restore_draft")
    }
    fn apply_pending(&mut self) -> Result<()> {
        self.trip("apply_pending")
    }
    fn verify(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Verif> {
        self.trip("verify")?;
        assert_eq!(consumed, self.committed.as_slice());
        if self.open {
            return Err(Error::InvalidDimension);
        }
        self.open = true;
        self.max_end = self.max_end.max(position + inputs.len() as i64);
        let mut outputs: Vec<i32> = inputs.iter().map(|&x| next(x)).collect();
        if let Some((i, v)) = self.bad_output
            && i < outputs.len()
        {
            outputs[i] = v;
        }
        Ok(Verif { inputs: inputs.to_vec(), outputs, position })
    }
    fn validate_verified(&self, v: &Verif, position: i64, inputs: &[i32]) -> Result<()> {
        self.log_len();
        if v.position != position || v.inputs != inputs {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn outputs<'a>(&self, v: &'a Verif) -> &'a [i32] {
        &v.outputs
    }
    fn commit_verified(&mut self, v: &mut Verif, rows: usize) -> Result<()> {
        self.trip("commit")?;
        self.committed.extend_from_slice(&v.inputs[..rows]);
        self.open = false;
        Ok(())
    }
    fn drain_verified(&mut self, _v: Verif) -> Result<()> {
        self.trip("drain_verified")
    }
    fn discard_window(&mut self) -> Result<()> {
        self.trip("discard_window")?;
        self.open = false;
        Ok(())
    }
    fn begin_adaptation(&mut self, round: u64) -> Result<u64> {
        self.trip("begin_adaptation")?;
        Ok(round)
    }
    fn join_adaptation(&mut self, work: u64) -> Result<()> {
        self.trip("join_adaptation")?;
        assert!(work > 0);
        Ok(())
    }
    fn wait_commit(&mut self) -> Result<()> {
        self.trip("wait_commit")
    }
}
impl Fake {
    fn log_len(&self) {}
}

fn config(max_t: usize, mtp: usize, suffix: usize) -> SpecConfig {
    SpecConfig::new_trained(SpecWindow { max_t, mtp_max_t: mtp }, 4096, VOCAB, suffix, false).unwrap()
}
fn prompt(n: usize) -> Vec<i32> {
    let mut v = vec![11];
    for i in 1..n {
        v.push(next(v[i - 1]));
    }
    v
}
/// Whole request: verify+commit, emit, finish_round until the controller stops.
fn drive(
    c: &mut OriginalSpecController,
    e: &mut Fake,
    cancel: &mut dyn FnMut() -> bool,
) -> std::result::Result<Vec<i32>, SpecError> {
    let mut out = Vec::new();
    while let Some(round) = c.verify_commit(e, &mut *cancel)? {
        out.extend_from_slice(round.tokens());
        c.finish_round(e, round, || 1.0, &mut *cancel)?;
    }
    Ok(out)
}
fn expected(prompt: &[i32], n: usize) -> Vec<i32> {
    let mut x = *prompt.last().unwrap();
    let mut v = Vec::new();
    for _ in 0..n {
        x = next(x);
        v.push(x);
    }
    v
}
fn begin(c: &mut OriginalSpecController, p: &[i32], max_new: usize, eos: &[i32]) {
    c.begin_request(p, max_new, 0.0, eos).unwrap();
}

/// The speculation setup of a run to the context's end: the verify width, the MTP chain cap, the suffix match and
/// whether the adaptive window policy is on.
#[derive(Clone, Copy)]
struct EndRunSetup {
    max_t: usize,
    mtp: usize,
    suffix: usize,
    adaptive: bool,
}

/// Upstream 41cf05a0 `e85567b6`: the window and the MTP chain near the context's end must stay inside `max_context`
/// cells (before: the whole request died with "ran out of context", or the draft wrote cells that do not exist).
fn run_to_the_end(
    max_context: i64,
    prompt_len: usize,
    max_new: usize,
    setup: EndRunSetup,
    min_p: f32,
) -> (Fake, Vec<i32>, OriginalSpecController) {
    let EndRunSetup { max_t, mtp, suffix, adaptive } = setup;
    let p = prompt(prompt_len);
    let mut e = Fake::new(&p[..prompt_len - 1]);
    let mut cfg = SpecConfig::new_trained(SpecWindow { max_t, mtp_max_t: mtp }, 64, VOCAB, suffix, false).unwrap();
    cfg.max_context = max_context;
    if adaptive {
        cfg = cfg.with_adaptive(Some(AdaptiveConfig::new(max_t, max_t - 1)));
    }
    let mut c = OriginalSpecController::new(cfg).unwrap();
    c.begin_request(&p, max_new, min_p, &[]).unwrap();
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
    (e, out, c)
}

/// Upstream 41cf05a0 `f332a855` / `894f133b` (LELEKA_NAN_GUARD, #879): a window whose output is not finite is not
/// emitted; upstream ends the request and its gateway repeats it. Here the window itself is run again from its
/// round's checkpoint.
fn guarded(guard: NanGuard, max_new: usize) -> (Fake, OriginalSpecController, Vec<i32>) {
    let p = prompt(6);
    let e = Fake::new(&p[..5]);
    let c = OriginalSpecController::new(config(4, 4, 0).with_nan_guard(guard)).unwrap();
    let _ = max_new;
    (e, c, p)
}

// STRA-507: an aborted round left its completed window in the verifier. The teardown of the device owners then
// closed the verifier by abandoning its graphs, and the bounded drain of that abandon poisoned the CUDA context, so
// every later request in the process refused. An abort now takes the window back, as the NaN guard's retry does.
#[test]
fn an_aborted_round_takes_its_window_back_so_the_verifier_holds_nothing_afterwards() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let mut calls = 0;
    let r = c.verify_commit(&mut e, &mut || {
        calls += 1;
        calls == 2
    });
    assert_eq!(r.err(), Some(SpecError::Cancelled));
    assert_eq!(
        (e.count("drain_verified"), e.count("restore_target"), e.count("restore_draft"), e.count("discard_window")),
        (1, 1, 1, 1),
        "drain, restore both, then take the window back"
    );
    assert!(!e.open, "the verifier holds no window once the cancelled round is undone");
    assert_eq!(e.committed.len(), 4, "nothing of the cancelled round was committed");
}

#[test]
fn an_aborted_round_whose_window_cannot_be_taken_back_keeps_the_primary_error() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.fail = Some(("discard_window", Error::CudaExecution));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let mut calls = 0;
    let r = c.verify_commit(&mut e, &mut || {
        calls += 1;
        calls == 2
    });
    assert_eq!(r.err(), Some(SpecError::Cancelled), "the cancel stays the error the request ends with");
    assert_eq!(e.count("discard_window"), 1, "the take-back was attempted once");
    assert!(e.open, "the verifier still holds it: the close that follows is the last resort, and it says so");
}

#[test]
fn a_failed_commit_leaves_no_window_behind_it_either() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.fail = Some(("commit", Error::CudaExecution));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    assert!(c.verify_commit(&mut e, &mut || false).is_err());
    assert!(!e.open, "the window of the failed commit was taken back too, not only a cancelled one");
}

mod adaptation_join_failure_is_reported;
mod config_rejects_out_of_range;
mod draft_idle_chain;
mod non_finite_window;
