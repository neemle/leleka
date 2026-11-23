//! The steps of `NativeServeHost::run_window` for the Original host: pool group, sampling and verification, window
//! report and PLE rows, in the order a window runs them. Separate so `run_window` stays a short sequence of steps.

use super::super::original_serve_pool::window_trace;
use super::super::output_native::{HeadSamplerChoice, SamplingWindow};
use super::{
    Error, InputStage, OriginalNativeHeadGraphResources, OriginalServeHost, OriginalServePool, OriginalVerifier,
    OriginalVerifyGraphResources, OriginalVerifyWindowResult, Result, ServeFailure, TargetStepOrigin, operator_line,
    profile,
};
use leleka_cuda_driver::{
    NativeHeadSampling, OriginalGpuStream, OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyWindowTokens,
};
use std::time::Instant;

/// One layer group through the expert pool, with the pool's wall time in the window trace. A pool refusal is kept in
/// `pool_error` (it is the cause; the driver error it provokes is its echo).
pub(super) fn run_pool_group<'ctx, P: OriginalServePool<'ctx>>(
    pool: &mut P,
    group: (OriginalVerifyCpuRows<'_>, &mut OriginalVerifyCpuSink<'_, 'ctx>, &mut OriginalGpuStream<'ctx>),
    pool_error: &mut Option<Error>,
) -> std::result::Result<(), leleka_cuda_driver::Error> {
    let (rows, sink, copy) = group;
    let group_clock = window_trace::now();
    let ran = pool.run_group(rows, sink, copy).map_err(|error| {
        *pool_error = Some(error);
        leleka_cuda_driver::Error::InvalidDriverValue("Original serve expert pool refused a layer group")
    });
    if let Some(c) = group_clock {
        window_trace::add(window_trace::POOL, c.elapsed().as_secs_f64() * 1e3);
    }
    ran
}

/// The operator's `DBG window` line: where the window's time went (only when the trace clock is on).
pub(super) fn report_window(window_clock: Option<Instant>, ple_ms: Option<f64>, rows: usize, verifier_ms: f64) {
    if let (Some(c), Some(ple_ms)) = (window_clock, ple_ms) {
        let total = c.elapsed().as_secs_f64() * 1e3;
        let sums = window_trace::take();
        let parts: Vec<String> =
            window_trace::NAMES.iter().zip(sums).map(|(name, v)| format!("{name}={v:.2}")).collect();
        eprintln!(
            "DBG window rows={rows} total={total:.2} ple={ple_ms:.2} sampling_setup={:.2} \
             verifier={verifier_ms:.2} gpu_wait_and_head={:.2} {}",
            total - ple_ms - verifier_ms,
            verifier_ms - sums[window_trace::POOL],
            parts.join(" ")
        );
    }
}

/// The cells the verify step fills besides its result.
struct Cells<'c> {
    pool_error: &'c mut Option<Error>,
    driver_failure: &'c mut Option<ServeFailure>,
    verifier_ms: &'c mut f64,
}

/// Run the window over the sampled head and the expert pool; a driver failure is kept with its class returned.
fn verify_sampled<'ctx, R, P>(
    verifier: &mut OriginalVerifier<'ctx, R>,
    window: (usize, &[i32], Option<&[f32]>),
    staged: (NativeHeadSampling<'_, 'ctx>, &mut P),
    cells: Cells<'_>,
) -> Result<OriginalVerifyWindowResult>
where
    R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    P: OriginalServePool<'ctx>,
{
    let (first, inputs, ple) = window;
    let (sampling, pool) = staged;
    let _p = profile::span("window.verifier");
    let verifier_clock = window_trace::now();
    let ran = verifier.run(
        OriginalVerifyWindowTokens { tokens: inputs, position: first, ple },
        sampling,
        |rows, sink, copy| run_pool_group(&mut *pool, (rows, sink, copy), &mut *cells.pool_error),
    );
    if let Some(c) = verifier_clock {
        *cells.verifier_ms = c.elapsed().as_secs_f64() * 1e3;
    }
    ran.map_err(|error| {
        let failure = ServeFailure::from(error);
        let class = failure.error;
        *cells.driver_failure = Some(failure);
        class
    })
}

/// What running one window produced: its result, the causes of a failure and the verifier's wall time.
pub(super) struct WindowRun {
    result: Result<OriginalVerifyWindowResult>,
    pool_error: Option<Error>,
    driver_failure: Option<ServeFailure>,
    pub(super) verifier_ms: f64,
}

impl WindowRun {
    fn empty() -> Self {
        Self { result: Err(Error::IdentityMismatch), pool_error: None, driver_failure: None, verifier_ms: 0.0 }
    }
    /// The cells the verify step fills, borrowed from this run.
    fn cells(&mut self) -> Cells<'_> {
        Cells {
            pool_error: &mut self.pool_error,
            driver_failure: &mut self.driver_failure,
            verifier_ms: &mut self.verifier_ms,
        }
    }
}

impl<'a, 'ctx, P: OriginalServePool<'ctx>> OriginalServeHost<'a, 'ctx, P> {
    /// The penalty history samples the window's rows, and inside it the verifier runs the window over the expert pool.
    pub(super) fn sample_and_verify<R>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        rows: (usize, &[i32], &[i32]),
        staged: (&TargetStepOrigin, Option<&[f32]>),
    ) -> WindowRun
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let (first, inputs, consumed) = rows;
        let (origin, ple) = staged;
        let mut history_span = profile::span("window.history");
        let (params, path, enabled) = (self.sampling.params, self.sampling.path, self.sampling.enabled());
        let mut run = WindowRun::empty();
        let Self { binding, session, history, pool, ledger, .. } = &mut *self;
        let cells = run.cells();
        let window = SamplingWindow { binding, session: &**session, origin, tail: consumed, tokens: inputs };
        #[rustfmt::skip]
        let result = history.with_sampling(window, HeadSamplerChoice { params, path, enabled },
            || if ledger.agrees_with(consumed) { Ok(()) } else { Err(Error::IdentityMismatch) },
            |sampling| {
                history_span.stop();
                verify_sampled(verifier, (first, inputs, ple), (sampling, &mut **pool), cells)
            });
        run.result = result;
        run
    }

    /// A good window is remembered by its origin; a failed one names the pool refusal that caused it (the driver error
    /// it
    /// provoked is its echo).
    pub(super) fn finish_window(
        &mut self,
        ran: WindowRun,
        origin: TargetStepOrigin,
    ) -> Result<OriginalVerifyWindowResult> {
        match ran.result {
            Ok(window) => {
                self.window_origin = Some(origin);
                Ok(window)
            }
            Err(error) => {
                if let Some(failure) = ran.driver_failure.as_ref() {
                    operator_line("window", failure);
                }
                Err(ran.pool_error.unwrap_or(error))
            }
        }
    }

    /// The window's per-layer-input rows for `inputs`, when the model needs them.
    pub(super) fn window_ple(&mut self, inputs: &[i32]) -> Result<Option<Vec<f32>>> {
        if !self.session.original_ple_required() {
            return Ok(None);
        }
        let predecessors = self.session.original_predecessors()?;
        Ok(Some(InputStage::original_window_ple(
            self.binding,
            self.kar.as_deref_mut(),
            self.context,
            predecessors,
            inputs,
        )?))
    }
}
