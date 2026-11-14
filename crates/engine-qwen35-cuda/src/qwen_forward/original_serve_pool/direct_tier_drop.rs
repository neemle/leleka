//! Closing of the direct tier (its Drop) and the small helpers of the direct path: the `LELEKA_CPU_ADMIT_EAGER`
//! switch, sink-write result mapping, native CPU error mapping and the per-row top-k selection check.

use super::{DirectTier, Error, Result, TOP_K};

impl Drop for DirectTier {
    fn drop(&mut self) {
        if let Some(lookahead) = &self.lookahead {
            let s = lookahead.stats();
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!(
                "leleka-serve router lookahead: {} layers submitted, {} skipped, {} experts warmed, {:.1} ms busy",
                s.submitted.load(Relaxed),
                s.skipped.load(Relaxed),
                s.predicted.load(Relaxed),
                s.busy_us.load(Relaxed) as f64 / 1e3
            );
        }
    }
}

/// `LELEKA_CPU_ADMIT_EAGER=off` keeps admission at an expert's first use (A/B control); default: every expert at open.
pub(super) fn admit_eager() -> bool {
    crate::settings::process().memory.pool.admit_eager
}

pub(super) fn sink_result(written: leleka_cuda_driver::Result<()>, failure: Option<Error>) -> Result<()> {
    match (written, failure) {
        (Ok(()), None) => Ok(()),
        (_, Some(error)) => Err(error),
        (Err(_), None) => Err(Error::CudaExecution),
    }
}

pub(super) fn native_cpu_error(error: leleka_native_cpu_expert::Error) -> super::super::cpu_expert_miss::CpuMissError {
    use super::super::cpu_expert_miss::CpuMissError as C;
    use leleka_native_cpu_expert::Error as E;
    match error {
        E::Shape => C::Shape,
        E::Unsupported => C::Unsupported,
        E::Allocation | E::BudgetExceeded => C::Allocation,
        E::NonFinite => C::NonFinite,
        E::NativeFailure | E::Closed => C::NativeFailure,
    }
}

pub(super) fn selection(ids: &[i32], row: usize) -> Result<[u32; TOP_K]> {
    let slice = ids.get(row * TOP_K..(row + 1) * TOP_K).ok_or(Error::InvalidDimension)?;
    let mut selected = [0u32; TOP_K];
    for (out, &id) in selected.iter_mut().zip(slice) {
        *out = u32::try_from(id).map_err(|_| Error::InvalidExpert)?;
    }
    Ok(selected)
}
