//! Resident-mirror support for the in-place fused T1 recurrence (STRA-169). Child of the mirror module: it needs the
//! private resident buffer, key and candidate constructor, and adds no new authority. The canonical immutable host
//! prior stays canonical; the candidate it returns is exactly the `MirrorNext` the unchanged `publish` consumes.
use crate::qwen_forward::gdn::shape_of;
use super::{
    DeviceBuffer, Error, GdnPrior, GdnStateMirror, MirrorNext, Result, allocate, driver_error, validate_values,
    GdnShape,
};

impl<'ctx> GdnStateMirror<'ctx> {
    /// Allocate the candidate state buffer, seed it from the prior, run `run` (the fused program, which updates the
    /// candidate IN PLACE and returns the host copy of the updated state) and wrap the result as the one candidate
    /// type `publish` accepts.
    ///
    /// `run` receives `Some(resident)` on a key hit (the fused program then seeds the candidate with the bit-exact
    /// device copy of the resident mirror) or `None` on a miss/rollback/reset, in which case the canonical host
    /// prior bytes have already been uploaded into the candidate here. The resident buffer is never written.
    pub(in crate::qwen_forward::gdn) fn with_fused_candidate<R>(
        &mut self,
        prior: &GdnPrior,
        run: impl FnOnce(Option<&DeviceBuffer<'ctx>>, &DeviceBuffer<'ctx>) -> Result<(R, Box<[f32]>)>,
    ) -> Result<(R, MirrorNext<'ctx>)> {
        self.admit_prior(prior)?;
        validate_values(prior.values(), shape_of(self.context).state)?;
        let hit = self.admit_resident(prior)?;
        let mut next = allocate(self.context, shape_of(self.context).state)?;
        let operation = self.run_candidate(prior, hit, &mut next, run);
        self.wrap_candidate(prior, next, operation)
    }
    fn run_candidate<R>(
        &self,
        prior: &GdnPrior,
        hit: bool,
        next: &mut DeviceBuffer<'ctx>,
        run: impl FnOnce(Option<&DeviceBuffer<'ctx>>, &DeviceBuffer<'ctx>) -> Result<(R, Box<[f32]>)>,
    ) -> Result<(R, Box<[f32]>)> {
        if !hit {
            self.seed_candidate(prior, next)?;
        }
        run(if hit { Some(self.resident_buffer()?) } else { None }, next)
    }
    // A miss/rollback/reset: the canonical host prior bytes go into the candidate.
    fn seed_candidate(&self, prior: &GdnPrior, next: &mut DeviceBuffer<'ctx>) -> Result<()> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(shape_of(self.context).state_bytes()).map_err(|_| Error::InputAllocation)?;
        for value in prior.values() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        if let Err(error) = next.copy_from(&bytes) {
            let primary = driver_error(error);
            if primary == Error::CudaExecution {
                self.failed.set(true);
            }
            return Err(primary);
        }
        Ok(())
    }
    fn wrap_candidate<R>(
        &self,
        prior: &GdnPrior,
        next: DeviceBuffer<'ctx>,
        operation: Result<(R, Box<[f32]>)>,
    ) -> Result<(R, MirrorNext<'ctx>)> {
        match operation {
            Ok((value, state)) => {
                if state.len() != shape_of(self.context).state {
                    if next.release().is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::InvalidDimension);
                }
                Ok((value, MirrorNext { context: self.context, source: prior.clone(), buffer: next, values: state }))
            }
            Err(primary) => {
                if primary == Error::CudaExecution {
                    self.failed.set(true);
                }
                if next.release().is_err() {
                    self.failed.set(true);
                }
                Err(primary)
            }
        }
    }
}
