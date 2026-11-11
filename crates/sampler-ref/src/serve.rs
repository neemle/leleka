//! The host side of the Original serve loop's per-request sampling (`generate.cpp`, `--serve`, the MTP verify
//! loop), as pure functions over the primitives of this crate.
//!
//! The serve loop (mode 17 speculative decoding under sampling) does, per request and per window:
//!
//! 1. once per request: build `req_sp` from the `GEN` keys (greedy iff `temperature <= 0`, `seed == 0` takes the
//!    steady clock, `min_p` clamped to `[0, 1]`, `penalty_last_n` clamped to `>= 0`, `counter = 0`) and hand it to
//!    the verifier (`ver.set_sampling`), the penalty-window length to the verifier (`ver.set_history`, capped at
//!    `kPenaltyWindowCap`) and to the drafter (`mtp.set_draft_sampling`, active only when coupled draft sampling is
//!    set up and the request is sampled) -> [`ServeSampling::new`];
//! 2. per window at position `p` with rows `window = [x, drafts...]`: stage `penalty_rows(consumed, window)` when
//!    penalties are on, run the verifier whose row `t` draws Philox counter `p + t` -> [`ServeSampling::window`];
//! 3. accept the longest draft prefix equal to the picks (`a`), commit `a + 1` input rows, emit up to `a + 1`
//!    picks stopping at the end-of-turn token or `max_new` -> [`settle_window`];
//! 4. unless that ended the request, stage the coupled draft history (the last `h` of `consumed' ++ [pick a]`)
//!    and draft again from cell `p + a` -> [`ServeSampling::draft_history_due`] / [`ServeSampling::draft_history`];
//! 5. the next window has `T` rows: all `mtp_t` while the previous draft chain's confidences stay at or above the
//!    request's `spec_min_p`, one row for the first window -> [`window_rows`].
//!
//! Nothing here touches a device: the GPU owners (`NativeHead` sampling, `OriginalMtpActor`) take exactly these
//! inputs. `tests/serve_loop.rs` runs the whole loop on a toy model and proves its token stream equals plain
//! sampled decoding for every window size, acceptance pattern and draft quality, which is the property the
//! Original's design rests on ("the output is a function of the seed alone").

use crate::chain::{PENALTY_WINDOW_CAP, SamplerParams};
use crate::coupled::{
    COUPLED_HIST_CAP, coupled_draft_cell, coupled_draft_counter, coupled_hist_base, penalty_rows,
};

/// Failures of the host logic (the Original would read unwritten slots or index out of range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeError {
    /// A window needs at least one row, at most [`MAX_WINDOW`].
    WindowRows,
    /// The position or a cell does not fit the counter arithmetic.
    Position,
    /// A token id below `-1` or a malformed history argument.
    Token,
}

/// The verifier's widest window (`kVerifyMaxT`).
pub const MAX_WINDOW: usize = 8;

/// The request's sampling as the serve loop stages it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServeSampling {
    params: SamplerParams,
    hist_n: usize,
    coupled_ready: bool,
}

/// What the verifier needs for one window.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowStage {
    /// `req_sp` with `counter = p`: row `t` draws counter `p + t`.
    pub params: SamplerParams,
    /// `T x hist_n` penalty history, row-major, `-1` padded in front; empty when penalties are off.
    pub history: Vec<i32>,
    pub hist_n: usize,
    pub rows: usize,
}

impl ServeSampling {
    /// `request` carries the request's `GEN` keys; its `seed` is `0` for "no seed". `steady_tick` is the steady
    /// clock reading the Original takes in that case (read once per request, never per draft or row).
    /// `coupled_ready`: coupled draft sampling is enabled (`STRATA_SPEC_COUPLED`) and its device setup succeeded.
    pub fn new(request: &SamplerParams, steady_tick: u64, coupled_ready: bool) -> Self {
        let mut params = *request;
        params.greedy = params.temperature <= 0.0;
        if params.seed == 0 {
            params.seed = steady_tick;
        }
        params.min_p = params.min_p.clamp(0.0, 1.0);
        params.penalty_last_n = params.penalty_last_n.max(0);
        params.counter = 0;
        let hist_n = (params.penalty_last_n as usize).min(PENALTY_WINDOW_CAP);
        Self {
            params,
            hist_n,
            coupled_ready,
        }
    }

    /// `req_sp`: for `ver.set_sampling` and `mtp.set_draft_sampling`.
    pub fn params(&self) -> &SamplerParams {
        &self.params
    }

    /// The penalty window length (`ver.set_history`); `0`: no history buffer is handed to the sampler.
    pub fn hist_n(&self) -> usize {
        self.hist_n
    }

    /// The request draws random numbers (otherwise every pick is the argmax).
    pub fn sampled(&self) -> bool {
        !self.params.greedy && self.params.temperature > 0.0
    }

    /// `MtpDrafter::set_draft_sampling`: `coupled_active_ = coupled_ok_ && !greedy && temperature > 0`.
    pub fn coupled_active(&self) -> bool {
        self.coupled_ready && self.sampled()
    }

    /// The parameters the coupled drafter stages for its rounds, `None` when drafts are the argmax.
    pub fn draft_params(&self) -> Option<&SamplerParams> {
        self.coupled_active().then_some(&self.params)
    }

    /// Stage one verify window at position `p`: `consumed` is what the session holds before it, `window[0]` the
    /// fed-back token and `window[1..]` the drafts.
    pub fn window(
        &self,
        p: u64,
        consumed: &[i32],
        window: &[i32],
    ) -> Result<WindowStage, ServeError> {
        let rows = check_window(p, consumed, window)?;
        let mut params = self.params;
        params.counter = p;
        let history = if self.hist_n > 0 {
            penalty_rows(consumed, window, rows, self.hist_n)
        } else {
            Vec::new()
        };
        Ok(WindowStage {
            params,
            history,
            hist_n: self.hist_n,
            rows,
        })
    }

    /// Whether the serve loop stages the coupled draft history after a window:
    /// `hist_n > 0 && mtp.coupled() && !eos && produced < max_new`.
    pub fn draft_history_due(&self, eos: bool, produced: usize, max_new: usize) -> bool {
        self.hist_n > 0 && self.coupled_active() && !eos && produced < max_new
    }

    /// `mtp.set_draft_history(consumed, next)`: the ring base, the last `hist_n` of `consumed ++ [next]`.
    pub fn draft_history(&self, consumed: &[i32], next: i32) -> Result<Vec<i32>, ServeError> {
        if next < 0 || consumed.iter().any(|&t| t < 0) {
            return Err(ServeError::Token);
        }
        let h = self.hist_n.min(COUPLED_HIST_CAP as usize);
        Ok(coupled_hist_base(consumed, next, h as i32))
    }

    /// The Philox counter of the verifying row for chain step `j` of a draft made after a window at `p` with `a`
    /// drafts accepted.
    pub fn draft_counter(p: i64, a: usize, j: usize) -> Result<u64, ServeError> {
        let a = i32::try_from(a).map_err(|_| ServeError::Position)?;
        let j = i32::try_from(j).map_err(|_| ServeError::Position)?;
        let cell = coupled_draft_cell(p, a, j);
        if cell < -1 {
            return Err(ServeError::Position);
        }
        Ok(coupled_draft_counter(cell))
    }
}

/// The number of rows of the next window (`T`): the full MTP window while each draft's confidence stays at or
/// above `spec_min_p`, one row for the first window of a request.
pub fn window_rows(
    mtp_t: usize,
    spec_min_p: f32,
    draft_probs: &[f32],
    first_window: bool,
) -> usize {
    if first_window {
        return 1;
    }
    if spec_min_p <= 0.0 {
        return mtp_t;
    }
    let mut t = 1;
    while t < mtp_t && draft_probs.get(t - 1).is_some_and(|&p| p >= spec_min_p) {
        t += 1;
    }
    t
}

/// What one verified window yields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settled {
    /// Drafts accepted: the longest prefix of `window[1..]` equal to the picks.
    pub accepted: usize,
    /// Picks emitted, `<= accepted + 1`, cut at `max_new` and after the first end-of-turn token.
    pub emitted: usize,
    /// An end-of-turn token was emitted.
    pub eos: bool,
}

/// Acceptance, then emission: `a` from the exact-match rule; `commit(a + 1)`; emit picks `0..=a` while
/// `produced < max_new` and no end-of-turn token was emitted.
pub fn settle_window(
    window: &[i32],
    picks: &[i32],
    eos_ids: &[i64],
    produced: usize,
    max_new: usize,
) -> Settled {
    let t = window.len().min(picks.len());
    let mut a = 0;
    while a + 1 < t && window[a + 1] == picks[a] {
        a += 1;
    }
    let (mut emitted, mut eos) = (0, false);
    for pick in picks.iter().take(a + 1) {
        if produced + emitted >= max_new || eos {
            break;
        }
        emitted += 1;
        eos = eos_ids.contains(&i64::from(*pick));
    }
    Settled {
        accepted: a,
        emitted,
        eos,
    }
}

/// The window checks of [`ServeSampling::window`]: the row count, the position range and the token ids.
fn check_window(p: u64, consumed: &[i32], window: &[i32]) -> Result<usize, ServeError> {
        let rows = window.len();
        if rows == 0 || rows > MAX_WINDOW {
            return Err(ServeError::WindowRows);
        }
        if p.checked_add(rows as u64)
            .is_none_or(|end| end > i64::MAX as u64)
        {
            return Err(ServeError::Position);
        }
        if consumed.iter().chain(window).any(|&t| t < 0) {
            return Err(ServeError::Token);
        }
    Ok(rows)
}

#[cfg(test)]
mod tests;
