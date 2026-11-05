//! Moved out of the parent module by STRA-338: impl DenseWeightCache (7).

#[allow(unused_imports)]
use super::*;


impl<'ctx> DenseWeightCache<'ctx> {
    pub(in super::super::super) fn gr_buffers(
        &self,
        entry: &GrResident,
    ) -> Result<[Option<&DeviceBuffer<'ctx>>; 4]> {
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
    ) -> Result<&super::super::super::chunk_modules::ChunkModules<'ctx>> {
        self.retained_context(binding, context)?;
        self.modules.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(crate) fn close(self) -> Result<()> {
        let mut error = self.mirror_failed.get().then_some(Error::CudaExecution);
        for guard in self.gdn_guards.take() {
            if let Err(e) = guard.close() {
                error.get_or_insert(driver_error(e));
            }
        }
        for buffer in self.gdn_scratch.take() {
            if let Err(e) = buffer.release() {
                error.get_or_insert(driver_error(e));
            }
        }
        if let Some(modules) = self.modules
            && let Err(e) = modules.close()
        {
            error.get_or_insert(e);
        }
        if let Some(selected) = self.qsa_selected
            && let Err(e) = selected.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(keys) = self.qsa_keys
            && let Err(e) = keys.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gdn_verification {
            let result = Rc::try_unwrap(slot)
                .map_err(|_| Error::IdentityMismatch)
                .and_then(|slot| slot.into_inner().close());
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_gdn_fused {
            let result = Rc::try_unwrap(owner)
                .map_err(|_| Error::IdentityMismatch)
                .and_then(|owner| owner.into_inner().close().map_err(driver_error));
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
        }
        if let Some(slot) = self.qsa_attention_workspace
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.qsa_input
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gdn_qk_workspace
            && let Err(e) = QkScratch::close(slot)
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gdn_input
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.gr_scratch
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        if let Some(slot) = self.router_scratch
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(e);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(slot) = self.gr_batch_workspace
            && let Err(e) = slot.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(queue) = self.ple_queue
            && let Err(e) = queue.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(queue) = self.ple_batch_queue
            && let Err(e) = queue.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(resources) = self.gdn_batch_resources
            && let Err(e) = resources.into_inner().close()
        {
            error.get_or_insert(e);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_qsa
            && let Err(e) = owner.into_inner().close()
        {
            error.get_or_insert(e);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.qsa_native_workspace
            && let Err(e) = owner.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(workspace) = self.native_batch_workspace
            && let Err(e) = workspace.into_inner().close()
        {
            error.get_or_insert(driver_error(e));
        }
        for mirror in self.gdn_mirrors.into_iter().flatten() {
            if let Err(e) = mirror.into_inner().close() {
                error.get_or_insert(e);
            }
        }
        for b in self.buffers {
            if let Err(e) = b.release() {
                error.get_or_insert(driver_error(e));
            }
        }
        if let Some(slabs) = self.slabs
            && let Err(e) = slabs.release()
        {
            error.get_or_insert(driver_error(e));
        }
        error.map_or(Ok(()), Err)
    }
}
