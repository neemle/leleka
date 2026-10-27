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

#[cfg(test)]
mod tests {
    use super::*;

    fn request(f: impl FnOnce(&mut SamplerParams)) -> SamplerParams {
        let mut p = SamplerParams {
            temperature: 0.8,
            ..SamplerParams::default()
        };
        f(&mut p);
        p
    }

    #[test]
    fn request_parameters_follow_the_serve_loop() {
        let s = ServeSampling::new(&request(|p| p.counter = 77), 555, true);
        assert_eq!(
            (s.params().seed, s.params().counter),
            (555, 0),
            "seed 0 takes the clock; counter restarts"
        );
        let s = ServeSampling::new(&request(|p| p.seed = 9), 555, true);
        assert_eq!(s.params().seed, 9);
        let s = ServeSampling::new(&request(|p| p.min_p = 3.0), 1, true);
        assert_eq!(s.params().min_p, 1.0);
        let s = ServeSampling::new(&request(|p| p.min_p = -1.0), 1, true);
        assert_eq!(s.params().min_p, 0.0);
        let s = ServeSampling::new(&request(|p| p.penalty_last_n = -5), 1, true);
        assert_eq!((s.params().penalty_last_n, s.hist_n()), (0, 0));
        let s = ServeSampling::new(&request(|p| p.penalty_last_n = 100_000), 1, true);
        assert_eq!((s.params().penalty_last_n, s.hist_n()), (100_000, 4096));
        // greedy iff temperature <= 0, whatever else the request says
        for (t, greedy) in [(0.0, true), (-1.0, true), (0.01, false)] {
            let s = ServeSampling::new(&request(|p| p.temperature = t), 1, true);
            assert_eq!((s.params().greedy, s.sampled()), (greedy, !greedy));
        }
    }

    #[test]
    fn coupled_drafting_needs_setup_and_a_sampled_request() {
        for (ready, temperature, active) in [
            (true, 0.8, true),
            (false, 0.8, false),
            (true, 0.0, false),
            (false, 0.0, false),
        ] {
            let s = ServeSampling::new(&request(|p| p.temperature = temperature), 1, ready);
            assert_eq!(s.coupled_active(), active);
            assert_eq!(s.draft_params().is_some(), active);
        }
    }

    #[test]
    fn a_window_draws_counter_p_plus_row_over_the_literal_histories() {
        let s = ServeSampling::new(&request(|p| p.penalty_last_n = 3), 1, true);
        let stage = s.window(40, &[1, 2, 3, 4], &[9, 10, 11]).unwrap();
        assert_eq!(stage.params.counter, 40);
        assert_eq!(stage.rows, 3);
        // rows: last 3 of consumed ++ window[..=t]
        assert_eq!(stage.history, vec![3, 4, 9, 4, 9, 10, 9, 10, 11]);
        let off = ServeSampling::new(&request(|_| {}), 1, true);
        assert!(off.window(0, &[], &[5]).unwrap().history.is_empty());
        assert_eq!(off.window(0, &[], &[]).unwrap_err(), ServeError::WindowRows);
        assert_eq!(
            off.window(0, &[], &[0; 9]).unwrap_err(),
            ServeError::WindowRows
        );
        assert_eq!(off.window(0, &[-1], &[5]).unwrap_err(), ServeError::Token);
        assert_eq!(
            off.window(u64::MAX, &[], &[5]).unwrap_err(),
            ServeError::Position
        );
    }

    #[test]
    fn the_draft_history_is_staged_only_when_it_will_be_read() {
        let s = ServeSampling::new(&request(|p| p.penalty_last_n = 4), 1, true);
        assert!(s.draft_history_due(false, 3, 10));
        assert!(
            !s.draft_history_due(true, 3, 10),
            "the request ended on a stop token"
        );
        assert!(!s.draft_history_due(false, 10, 10), "max_new reached");
        let off = ServeSampling::new(&request(|_| {}), 1, true);
        assert!(
            !off.draft_history_due(false, 0, 10),
            "no penalties, no history"
        );
        let no_setup = ServeSampling::new(&request(|p| p.penalty_last_n = 4), 1, false);
        assert!(!no_setup.draft_history_due(false, 0, 10));
        assert_eq!(s.draft_history(&[1, 2, 3], 9).unwrap(), vec![1, 2, 3, 9]);
        assert_eq!(s.draft_history(&[0, 1, 2, 3], 9).unwrap(), vec![1, 2, 3, 9]);
        assert_eq!(s.draft_history(&[], 9).unwrap(), vec![-1, -1, -1, 9]);
        assert_eq!(s.draft_history(&[], -1).unwrap_err(), ServeError::Token);
    }

    #[test]
    fn draft_counters_are_the_verifying_rows() {
        // after a window at p with a accepted, draft j is verified by row j of the window at p + a + 1
        for p in [0i64, 1, 17, 1000] {
            for a in 0..8usize {
                for j in 0..7usize {
                    assert_eq!(
                        ServeSampling::draft_counter(p, a, j).unwrap(),
                        (p + a as i64 + 1) as u64 + j as u64
                    );
                }
            }
        }
        assert_eq!(
            ServeSampling::draft_counter(-1, 0, 0).unwrap(),
            0,
            "draft_first for a window at p = 0"
        );
        assert_eq!(
            ServeSampling::draft_counter(-2, 0, 0).unwrap_err(),
            ServeError::Position
        );
    }

    #[test]
    fn window_rows_follow_the_confidence_floor() {
        assert_eq!(window_rows(5, 0.3, &[0.9; 4], true), 1);
        assert_eq!(window_rows(5, 0.0, &[], false), 5);
        assert_eq!(window_rows(5, 0.3, &[0.9, 0.5, 0.2, 0.9], false), 3);
        assert_eq!(window_rows(5, 0.3, &[0.1, 0.9, 0.9, 0.9], false), 1);
        assert_eq!(window_rows(5, 0.3, &[0.9, 0.9, 0.9, 0.9], false), 5);
        assert_eq!(window_rows(1, 0.3, &[0.9], false), 1);
    }

    #[test]
    fn settling_a_window_follows_the_emit_loop() {
        // window [x, 7, 8, 9]; picks 7, 8, 5, 6: two drafts accepted, three picks emitted
        let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[], 0, 100);
        assert_eq!(
            s,
            Settled {
                accepted: 2,
                emitted: 3,
                eos: false
            }
        );
        // a stop token among the emitted picks ends the request after it
        let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[8], 0, 100);
        assert_eq!(
            s,
            Settled {
                accepted: 2,
                emitted: 2,
                eos: true
            }
        );
        // max_new cuts the emission
        let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[], 98, 100);
        assert_eq!(
            s,
            Settled {
                accepted: 2,
                emitted: 2,
                eos: false
            }
        );
        let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[], 100, 100);
        assert_eq!(s.emitted, 0);
        // nothing accepted: one pick
        assert_eq!(settle_window(&[1, 7], &[2, 3], &[], 0, 9).emitted, 1);
        assert_eq!(
            settle_window(&[1], &[2], &[], 0, 9),
            Settled {
                accepted: 0,
                emitted: 1,
                eos: false
            }
        );
    }
}
