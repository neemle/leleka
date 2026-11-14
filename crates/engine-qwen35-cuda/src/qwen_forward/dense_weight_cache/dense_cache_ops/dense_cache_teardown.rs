//! Buffer access and teardown of the dense weight cache: GR buffers, counters, chunk modules and the consuming close,
//! which releases scratch, modules, batch workspaces, buffers and slabs and keeps the first error.

use super::{
    Context, DenseCacheCounters, DenseWeightCache, DeviceBuffer, Error, GrResident, ModelBinding, QkScratch, Rc,
    Result, driver_error,
};

impl<'ctx> DenseWeightCache<'ctx> {
    pub(in super::super::super) fn gr_buffers(&self, entry: &GrResident) -> Result<[Option<&DeviceBuffer<'ctx>>; 4]> {
        if !Rc::ptr_eq(&self.owner, &entry.owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok([
            entry.buffers[0].map(|i| self.buffer(i)).transpose()?,
            entry.buffers[1].map(|i| self.buffer(i)).transpose()?,
            entry.buffers[2].map(|i| self.buffer(i)).transpose()?,
            entry.buffers[3].map(|i| self.buffer(i)).transpose()?,
        ])
    }
    pub(crate) fn counters(&self) -> DenseCacheCounters {
        self.counters.get()
    }
    pub(in super::super::super) fn chunk_modules(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&super::super::super::chunk_module_owners::ChunkModules<'ctx>> {
        self.retained_context(binding, context)?;
        self.modules.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(crate) fn close(mut self) -> Result<()> {
        let mut error = self.mirror_failed.get().then_some(Error::CudaExecution);
        self.close_scratch_and_modules(&mut error);
        self.close_attention_scratch(&mut error);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        self.close_batch_workspaces(&mut error);
        self.close_buffers_and_slabs(&mut error);
        error.map_or(Ok(()), Err)
    }
    fn close_scratch_and_modules(&mut self, error: &mut Option<Error>) {
        for guard in self.workspaces.gdn_guards.take() {
            close_into(error, Some(guard), |guard| guard.close().map_err(driver_error));
        }
        for buffer in self.workspaces.gdn_scratch.take() {
            close_into(error, Some(buffer), |buffer| buffer.release().map_err(driver_error));
        }
        close_into(error, self.modules.take(), |modules| modules.close());
        close_into(error, self.workspaces.qsa_selected.take(), |selected| selected.into_inner().close());
        close_into(error, self.workspaces.qsa_keys.take(), |keys| keys.into_inner().close());
        close_into(error, self.workspaces.gdn_verification.take(), |slot| {
            Rc::try_unwrap(slot).map_err(|_| Error::IdentityMismatch).and_then(|slot| slot.into_inner().close())
        });
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        close_into(error, self.workspaces.native_gdn_fused.take(), |owner| {
            Rc::try_unwrap(owner)
                .map_err(|_| Error::IdentityMismatch)
                .and_then(|owner| owner.into_inner().close().map_err(driver_error))
        });
    }
    fn close_attention_scratch(&mut self, error: &mut Option<Error>) {
        close_into(error, self.workspaces.qsa_attention_workspace.take(), |slot| slot.into_inner().close());
        close_into(error, self.workspaces.qsa_input.take(), |slot| slot.into_inner().close());
        close_into(error, self.workspaces.gdn_qk_workspace.take(), QkScratch::close);
        close_into(error, self.workspaces.gdn_input.take(), |slot| slot.into_inner().close());
        close_into(error, self.workspaces.gr_scratch.take(), |slot| slot.into_inner().close());
        close_into(error, self.workspaces.router_scratch.take(), |slot| slot.into_inner().close());
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn close_batch_workspaces(&mut self, error: &mut Option<Error>) {
        close_into(error, self.workspaces.gr_batch_workspace.take(), |slot| {
            slot.into_inner().close().map_err(driver_error)
        });
        close_into(error, self.workspaces.ple_queue.take(), |queue| queue.into_inner().close().map_err(driver_error));
        close_into(error, self.workspaces.ple_batch_queue.take(), |queue| {
            queue.into_inner().close().map_err(driver_error)
        });
        close_into(error, self.workspaces.gdn_batch_resources.take(), |resources| resources.into_inner().close());
        close_into(error, self.workspaces.native_qsa.take(), |owner| owner.into_inner().close());
        close_into(error, self.workspaces.qsa_native_workspace.take(), |owner| {
            owner.into_inner().close().map_err(driver_error)
        });
        close_into(error, self.workspaces.native_batch_workspace.take(), |workspace| {
            workspace.into_inner().close().map_err(driver_error)
        });
    }
    fn close_buffers_and_slabs(&mut self, error: &mut Option<Error>) {
        for mirror in std::mem::take(&mut self.gdn_mirrors).into_iter().flatten() {
            close_into(error, Some(mirror), |mirror| mirror.into_inner().close());
        }
        for b in std::mem::take(&mut self.buffers) {
            close_into(error, Some(b), |b| b.release().map_err(driver_error));
        }
        close_into(error, self.slabs.take(), |slabs| slabs.release().map_err(driver_error));
    }
}

/// Runs one release and keeps the first failure of the whole close.
fn close_into<T>(error: &mut Option<Error>, item: Option<T>, close: impl FnOnce(T) -> Result<()>) {
    if let Some(item) = item
        && let Err(e) = close(item)
    {
        error.get_or_insert(e);
    }
}
