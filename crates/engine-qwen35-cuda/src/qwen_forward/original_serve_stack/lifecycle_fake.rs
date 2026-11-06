//! A scripted device for the request lifecycle (STRA-338 S15, test support only).
//!
//! `FakeStack` is an `OriginalServeStack` without a GPU. It implements the two request-level seams of the real stack:
//! `RequestOwners` (driven by the real `run_request`) and `ServeDevice` (driven by the real `generate` of the Original
//! serve loop). Below it, `FakeDevice` implements the per-round seam (`OriginalServePort`, driven by the real
//! `OriginalServeEngine`, `OriginalSpecController` and `serve_request`) and the prefix cache's device seam
//! (`PrefixDevice`, driven by the real `PrefixServe` and `PromptPlan`).
//!
//! The device is scripted by a `Script`: how long a prompt chunk and a verify round take on a `ManualClock`, how many
//! drafted tokens each draft call gets accepted, and where a chunk or a round fails or the client cancels. The model is
//! a fixed permutation of the printable ASCII range (`model`), so the text a request must produce is known in advance,
//! whatever the acceptance pattern is.
//!
//! What this mirrors and does not share with the stack: the glue of `prefill_actions` and `decode_phase` (plan, cancel
//! check, chunk, prefix bookkeeping; engine, controller, serve loop). It lives in `stack.rs`, sized to a screen; S19
//! moves the original into a generic lifecycle that both the stack and this fake call.
use crate::qwen_forward::contract::Error;
use leleka_obs::time::ManualClock;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

mod port;
mod prefix;
mod stack;

pub(crate) use prefix::{FakeBlock, FakeState};
pub(crate) use stack::FakeStack;

/// The vocabulary of the pinned model (the stack's own constant): the request's stop set holds `<|endoftext|>`,
/// above 248000.
pub(crate) const VOCAB: u32 = 248_320;
/// The prefix cache's grid and block size in the fake (the smallest the cache admits).
pub(crate) const GRID: usize = 256;
const CELLS: usize = 1 << 16;
const FIRST: i32 = 33;
const SPAN: i32 = 90;

/// The scripted model: the token that follows `x`. A permutation of the printable ASCII range 33..=122, so every
/// token is
/// a single byte of text and no two continuations collide.
pub(crate) fn model(x: i32) -> i32 {
    FIRST + ((x - FIRST) * 7 + 1).rem_euclid(SPAN)
}

/// A token in the same range that the model does not produce after `x`: a draft that gets rejected.
pub(crate) fn wrong(x: i32) -> i32 {
    FIRST + (x - FIRST + 1).rem_euclid(SPAN)
}

/// The `count` tokens the model generates after `last`.
pub(crate) fn greedy_continuation(last: i32, count: usize) -> Vec<i32> {
    std::iter::successors(Some(model(last)), |&t| Some(model(t)))
        .take(count)
        .collect()
}

/// What the device does, per request. Failures fire once.
#[derive(Clone, Debug, Default)]
pub(crate) struct Script {
    /// Milliseconds a prompt chunk takes on the manual clock.
    pub(crate) chunk_ms: u64,
    /// Milliseconds a verify round takes.
    pub(crate) round_ms: u64,
    /// Drafted tokens accepted by the n-th draft call of a request; the last entry repeats, empty = all of them.
    pub(crate) accept: Vec<usize>,
    /// The n-th prompt chunk of a request fails (the cells it had begun to write stay written).
    pub(crate) fail_chunk: Option<usize>,
    /// The n-th verify round of a request fails.
    pub(crate) fail_round: Option<usize>,
    /// The client cancels while the n-th verify round runs (the flag is raised from inside the device).
    pub(crate) cancel_in_round: Option<usize>,
}

impl Script {
    /// Drafted tokens the `n`-th draft call of a request gets accepted.
    pub(crate) fn accepted(&self, n: usize) -> usize {
        match self.accept.len() {
            0 => usize::MAX,
            len => self.accept[n.min(len - 1)],
        }
    }
}

/// An in-flight asynchronous commit: published by `wait_commit`.
struct Pending {
    keep: usize,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
}

/// Everything the device holds: the positional buffer and recurrent state of the prefill side, the committed branch
/// of the
/// decode side, the clock, the script's counters and a log of what the lifecycle asked of it.
pub(crate) struct DeviceState {
    pub(crate) script: Script,
    clock: ManualClock,
    /// The cancel flag of the request, raised by `Script::cancel_in_round`.
    cancel: Option<Arc<AtomicBool>>,
    cells: Vec<i32>,
    position: u64,
    digest: u64,
    committed: Vec<i32>,
    sampler_cell: i64,
    pending: Option<Pending>,
    chunks: usize,
    rounds: usize,
    drafts: usize,
    log: Vec<String>,
}

/// A shared handle on the device: the stack, the engine's port and the prefix cache's device are the same hardware.
#[derive(Clone)]
pub(crate) struct FakeDevice(Rc<RefCell<DeviceState>>);

impl FakeDevice {
    pub(crate) fn new(script: Script, clock: ManualClock) -> Self {
        Self(Rc::new(RefCell::new(DeviceState {
            script,
            clock,
            cancel: None,
            cells: vec![-1; CELLS],
            position: 0,
            digest: 0,
            committed: Vec::new(),
            sampler_cell: 0,
            pending: None,
            chunks: 0,
            rounds: 0,
            drafts: 0,
            log: Vec::new(),
        })))
    }

    /// The device state, for a test that changes the script between requests.
    pub(crate) fn state(&self) -> std::cell::RefMut<'_, DeviceState> {
        self.0.borrow_mut()
    }

    /// Hand the device the flag it raises when `Script::cancel_in_round` fires.
    pub(crate) fn watch_cancel(&self, flag: Arc<AtomicBool>) {
        self.0.borrow_mut().cancel = Some(flag);
    }

    pub(crate) fn log(&self, line: impl Into<String>) {
        self.0.borrow_mut().log.push(line.into());
    }

    /// The log lines that start with `prefix`.
    pub(crate) fn lines(&self, prefix: &str) -> Vec<String> {
        self.0
            .borrow()
            .log
            .iter()
            .filter(|l| l.starts_with(prefix))
            .cloned()
            .collect()
    }

    /// Prompt tokens the session holds.
    pub(crate) fn position(&self) -> u64 {
        self.0.borrow().position
    }

    /// The owners back at the empty prompt.
    pub(crate) fn reset(&self) {
        let mut s = self.0.borrow_mut();
        s.position = 0;
        s.digest = 0;
        s.committed.clear();
        s.pending = None;
        s.log.push("reset".into());
    }

    /// A request's counters start again: the script's indices are per request.
    pub(crate) fn begin_request(&self) {
        let mut s = self.0.borrow_mut();
        s.chunks = 0;
        s.rounds = 0;
        s.drafts = 0;
    }

    /// Read one prompt chunk into the session; a scripted failure leaves half of its cells written.
    pub(crate) fn read_chunk(&self, tokens: &[i32], first: usize) -> Result<(), Error> {
        let mut s = self.0.borrow_mut();
        s.clock.advance_ms(s.script.chunk_ms);
        let index = s.chunks;
        s.chunks += 1;
        s.log
            .push(format!("chunk first={first} count={}", tokens.len()));
        if first as u64 != s.position {
            return Err(Error::IdentityMismatch);
        }
        if s.script.fail_chunk == Some(index) {
            s.script.fail_chunk = None;
            let half = tokens.len() / 2;
            s.cells[first..first + half].copy_from_slice(&tokens[..half]);
            return Err(Error::CudaExecution);
        }
        s.cells[first..first + tokens.len()].copy_from_slice(tokens);
        for &t in tokens {
            s.digest = s.digest.wrapping_mul(1_000_003).wrapping_add(t as u64 + 7);
        }
        s.position += tokens.len() as u64;
        Ok(())
    }

    /// The decode starts: the session holds exactly `prompt[..n-1]` and the last prompt token is the first verify
    /// input.
    pub(crate) fn begin_decode(&self, prompt: &[i32]) -> Result<(), Error> {
        let mut s = self.0.borrow_mut();
        let n = prompt.len();
        if s.position != n as u64 - 1 || s.cells[..n - 1] != prompt[..n - 1] {
            return Err(Error::IdentityMismatch);
        }
        s.committed = prompt.to_vec();
        s.sampler_cell = n as i64 - 1;
        s.rounds = 0;
        s.drafts = 0;
        Ok(())
    }

    /// One verify round starts: the clock moves, and the script may fail it or cancel the client.
    pub(crate) fn begin_round(&self) -> Result<(), Error> {
        let mut s = self.0.borrow_mut();
        s.clock.advance_ms(s.script.round_ms);
        let index = s.rounds;
        s.rounds += 1;
        if s.script.cancel_in_round == Some(index) {
            s.script.cancel_in_round = None;
            if let Some(flag) = s.cancel.as_ref() {
                flag.store(true, Ordering::Release);
            }
        }
        if s.script.fail_round == Some(index) {
            s.script.fail_round = None;
            return Err(Error::CudaExecution);
        }
        Ok(())
    }

    /// The picks of one draft call: a chain of the model from `start`, correct for the first `accept` picks.
    pub(crate) fn draft_chain(
        &self,
        start: i32,
        max_drafts: usize,
        min_p: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut s = self.0.borrow_mut();
        let accept = s.script.accepted(s.drafts);
        s.drafts += 1;
        let (mut ids, mut probabilities) = (Vec::new(), Vec::new());
        let mut right = model(start);
        while ids.len() < max_drafts.max(1) && probabilities.last().is_none_or(|&p| p >= min_p) {
            ids.push(if ids.len() < accept {
                right
            } else {
                wrong(right)
            });
            probabilities.push(0.9);
            right = model(right);
        }
        (ids, probabilities)
    }
}
