//! Steps of `NativeServeHost::run_window` for the Original host, moved out of it by STRA-338 (size): each helper does
//! one step
//! of the window in the order `run_window` ran it.

use super::super::original_serve_pool::window_trace;
#[allow(unused_imports)]
use super::*;
use leleka_cuda_driver::{OriginalGpuStream, OriginalVerifyCpuRows, OriginalVerifyCpuSink};
use std::time::Instant;

/// One layer group through the expert pool, with the pool's wall time in the window trace. A pool refusal is kept in
/// `pool_error` (it is the cause; the driver error it provokes is its echo).
pub(super) fn run_pool_group<'ctx, P: OriginalServePool<'ctx> + ?Sized>(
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
            "DBG window rows={rows} total={total:.2} ple={ple_ms:.2} sampling_setup={:.2} \n             verifier={verifier_ms:.2} gpu_wait_and_head={:.2} {}",
            total - ple_ms - verifier_ms,
            verifier_ms - sums[window_trace::POOL],
            parts.join(" ")
        );
    }
}

impl<'a, 'ctx> OriginalServeHost<'a, 'ctx> {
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
