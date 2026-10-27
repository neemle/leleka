//! Resident-mirror support for the in-place fused T1 recurrence (STRA-169). Child of the mirror module: it needs the
//! private resident buffer, key and candidate constructor, and adds no new authority. The canonical immutable host
//! prior stays canonical; the candidate it returns is exactly the `MirrorNext` the unchanged `publish` consumes.
use super::*;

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
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !prior.mirror_admits(&self.binding, self.layer) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(prior.values(), STATE_ELEMENTS)?;
        let resident = self.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if resident.len() != MIRROR_BYTES {
            return Err(Error::InvalidDimension);
        }
        preflight_budget(self.context.budget_bytes(), self.context.allocated_bytes())?;
        let hit = self.key.as_ref().is_some_and(|key| key.matches(prior));
        #[cfg(test)]
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        let mut next = allocate(self.context, STATE_ELEMENTS)?;
        let operation = (|| -> Result<(R, Box<[f32]>)> {
            if !hit {
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(MIRROR_BYTES)
                    .map_err(|_| Error::InputAllocation)?;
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
            }
            run(if hit { Some(resident) } else { None }, &next)
        })();
        match operation {
            Ok((value, state)) => {
                if state.len() != STATE_ELEMENTS {
                    if next.release().is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::InvalidDimension);
                }
                Ok((
                    value,
                    MirrorNext {
                        context: self.context,
                        source: prior.clone(),
                        buffer: next,
                        values: state,
                    },
                ))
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
