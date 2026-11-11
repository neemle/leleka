//! Sampled mode-17 serving: the glue between `leleka_sampler_ref::serve::ServeSampling` (the serve loop's
//! per-request sampling plumbing, tested natively against a toy model in `crates/sampler-ref/tests/serve_loop.rs`)
//! and the cuda-driver owners, which take `leleka_cuda_driver::SamplerParams`.
//!
//! Nothing here runs a device; it only produces the exact inputs the Original's serve loop stages. The serve
//! engine's `OriginalServePort` implementation calls it like this (generate.cpp line numbers in brackets):
//!
//! * request start [5362-5382]: `SampledServe::new(&request_sampler(..), clock_seed(), actor.coupled())`, then
//!   `ver.set_sampling(sampled.driver_params())`, `ver.set_history(sampled.hist_n())`, and
//!   `actor.set_draft_sampling(sampled.driver_params())` (a no-op unless coupled and sampled);
//! * `OriginalServePort::run_window(position, inputs, consumed)` [5524-5538]: `sampled.window(position, consumed,
//!   inputs)`; upload `history` (T x hist_n) to the verifier's history buffer when `hist_n > 0`, sample the
//!   head with `NativeHeadSampling { position, params: window.params, history, history_len: hist_n, .. }`;
//! * `OriginalServePort::stage_draft_history(consumed, next)` [5570-5573]: only when `sampled.draft_history_due(eos,
//!   produced, max_new)`, `actor.set_draft_history(consumed, next)` (its host ring base equals
//!   `sampled.draft_history(consumed, next)`, which is what the tests compare);
//! * `OriginalServePort::draft_committed(.., coupled)`: `coupled` is `sampled.coupled_active()`.
//!
//! `backend.rs` then replaces its `sampling is unavailable with MTP` refusal by building a `SampledServe` from the
//! same `request_sampler` result and giving it to the port (see `docs/port-remaining.md`, item 3).
use super::contract::{Error, Result};
use leleka_cuda_driver::SamplerParams as DriverParams;
use leleka_sampler_ref::chain::SamplerParams;
use leleka_sampler_ref::serve::{ServeError, ServeSampling};

fn map(error: ServeError) -> Error {
    match error {
        ServeError::WindowRows => Error::InvalidDimension,
        ServeError::Position => Error::Overflow,
        ServeError::Token => Error::InvalidToken,
    }
}

/// The 64-byte kernel parameter block for resolved request parameters.
pub(crate) fn driver_params(p: &SamplerParams) -> Result<DriverParams> {
    let mut d = DriverParams::default();
    d.top_k = p.top_k;
    d.top_p = p.top_p;
    d.min_p = p.min_p;
    d.temperature = p.temperature;
    d.min_keep = p.min_keep;
    d.penalty_last_n = p.penalty_last_n;
    d.penalty_repeat = p.penalty_repeat;
    d.penalty_freq = p.penalty_freq;
    d.penalty_present = p.penalty_present;
    d.seed = p.seed;
    d.counter = p.counter;
    d.greedy = p.greedy;
    d.for_request().map_err(|_| Error::InvalidDimension)
}

/// What the verifier needs for one window.
pub(crate) struct DriverWindow {
    /// `counter = p`: row `t` draws `p + t`.
    pub(crate) params: DriverParams,
    /// `T x hist_n`, row-major, `-1` padded in front; empty when penalties are off.
    pub(crate) history: Box<[i32]>,
    pub(crate) hist_n: usize,
    pub(crate) rows: usize,
}

pub(crate) struct SampledServe {
    sampling: ServeSampling,
    driver: DriverParams,
}

impl SampledServe {
    /// `request` is the resolved request sampling (seed `0` = none); `steady_tick` the clock reading taken once for
    /// this request; `coupled_ready` is `OriginalMtpActor::coupled()`.
    pub(crate) fn new(request: &SamplerParams, steady_tick: u64, coupled_ready: bool) -> Result<Self> {
        let sampling = ServeSampling::new(request, steady_tick, coupled_ready);
        let driver = driver_params(sampling.params())?;
        Ok(Self { sampling, driver })
    }

    /// `req_sp` (counter 0) for `set_sampling` / `set_draft_sampling`.
    pub(crate) fn driver_params(&self) -> &DriverParams {
        &self.driver
    }

    pub(crate) fn hist_n(&self) -> usize {
        self.sampling.hist_n()
    }

    pub(crate) fn sampled(&self) -> bool {
        self.sampling.sampled()
    }

    pub(crate) fn coupled_active(&self) -> bool {
        self.sampling.coupled_active()
    }

    pub(crate) fn window(&self, position: i64, consumed: &[i32], window: &[i32]) -> Result<DriverWindow> {
        let p = u64::try_from(position).map_err(|_| Error::InvalidPosition)?;
        let stage = self.sampling.window(p, consumed, window).map_err(map)?;
        Ok(DriverWindow {
            params: driver_params(&stage.params)?,
            history: stage.history.into_boxed_slice(),
            hist_n: stage.hist_n,
            rows: stage.rows,
        })
    }

    pub(crate) fn draft_history_due(&self, eos: bool, produced: usize, max_new: usize) -> bool {
        self.sampling.draft_history_due(eos, produced, max_new)
    }

    pub(crate) fn draft_history(&self, consumed: &[i32], next: i32) -> Result<Box<[i32]>> {
        Ok(self.sampling.draft_history(consumed, next).map_err(map)?.into_boxed_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::super::original_sampler::{
        PENALTY_WINDOW_CAP, coupled_hist_base, penalty_rows, request_params, target_params,
    };
    use super::*;

    fn request() -> SamplerParams {
        SamplerParams {
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            temperature: 0.7,
            min_keep: 1,
            penalty_last_n: 9,
            penalty_repeat: 1.2,
            penalty_freq: 0.1,
            penalty_present: 0.2,
            seed: 0,
            counter: 13,
            greedy: false,
        }
    }

    #[test]
    fn request_parameters_equal_the_existing_driver_helper() {
        for temperature in [0.0f32, -0.5, 0.7] {
            for min_p in [-1.0f32, 0.05, 2.0] {
                for penalty_last_n in [-3, 0, 9, 100_000] {
                    let r = SamplerParams { temperature, min_p, penalty_last_n, ..request() };
                    let served = SampledServe::new(&r, 4242, true).unwrap();
                    // the already merged helper: seed from the clock when absent, clamps, counter 0
                    let mut d = driver_params(&r).unwrap();
                    d.counter = 0;
                    let want = request_params(d, 4242).unwrap();
                    assert_eq!(served.driver_params(), &want, "{r:?}");
                    assert_eq!(served.sampled(), !want.greedy);
                }
            }
        }
    }

    #[test]
    fn windows_equal_the_existing_host_helpers() {
        let served = SampledServe::new(&SamplerParams { seed: 5, ..request() }, 1, true).unwrap();
        let consumed: Vec<i32> = (0..30).map(|i| (i * 7 % 50) as i32).collect();
        for t in 1..=8usize {
            let window: Vec<i32> = (0..t as i32).map(|i| 100 + i).collect();
            let staged = served.window(31, &consumed, &window).unwrap();
            assert_eq!(&*staged.history, &*penalty_rows(&consumed, &window, 9).unwrap());
            assert_eq!(staged.params, target_params(*served.driver_params(), 31, t).unwrap());
            assert_eq!((staged.hist_n, staged.rows), (9, t));
        }
        let base = served.draft_history(&consumed, 77).unwrap();
        assert_eq!(&*base, &coupled_hist_base(&consumed, 77, 9).unwrap()[PENALTY_WINDOW_CAP - 9..]);
        assert!(served.window(-1, &consumed, &[1]).is_err());
        assert!(served.window(0, &consumed, &[]).is_err());
        assert!(served.draft_history(&consumed, -1).is_err());
    }
}
