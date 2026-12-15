//! End of life of a `GdnChunkDevice`: seal the chunk, return scratch and guards, adopt the final state, clean up.
//! Covers the ordinary chunk and the MTP verification variant. Cleanup keeps the first failure, frees the rest.
use crate::qwen_forward::gdn::shape_of;

use super::{
    DenseWeightCache, Error, GdnChunkDevice, GdnChunkSeal, GdnPrior, GdnShape, ModelBinding, Result, download,
    download_unchecked, driver_error, pool_enabled,
};

impl<'ctx> GdnChunkDevice<'ctx> {
    pub(in crate::qwen_forward) fn finish(
        mut self,
        seal: GdnChunkSeal,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<GdnPrior> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight {
            return Err(Error::IdentityMismatch);
        }
        seal.validate(&self.start, self.cursor)?;
        cache.retained_context(binding, self.context)?;
        let prior = self.sealed_prior(&seal, binding.settings())?;
        // Complete scratch/guard cleanup before adopting a live mirror identity.
        self.return_scratch_and_guard(cache)?;
        self.adopt_final_state(binding, cache, &prior)?;
        self.valid = false;
        Ok(prior)
    }
    fn sealed_prior(&mut self, seal: &GdnChunkSeal, settings: &crate::settings::Settings) -> Result<GdnPrior> {
        // `from_chunk_boundary` below scans the same values for finiteness;
        // with the pool switch the first scan (in `download`) is skipped.
        let values = if pool_enabled(settings) {
            download_unchecked(self.state.as_ref().ok_or(Error::IdentityMismatch)?, shape_of(self.context).state)?
        } else {
            download(self.state.as_ref().ok_or(Error::IdentityMismatch)?, shape_of(self.context).state)?
        };
        GdnPrior::from_chunk_boundary(
            self.start.prior(),
            seal,
            values,
            self.history.take().ok_or(Error::IdentityMismatch)?,
        )
    }
    fn return_scratch_and_guard(&mut self, cache: &DenseWeightCache<'ctx>) -> Result<()> {
        if let Some(next) = self.next.take() {
            cache.return_gdn_scratch(next).inspect_err(|_| self.failed.set(true))?;
        }
        if let Some(guard) = self.guard.take() {
            cache.return_gdn_guard(guard).inspect_err(|_| self.failed.set(true))?;
        }
        Ok(())
    }
    fn adopt_final_state(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        prior: &GdnPrior,
    ) -> Result<()> {
        let mut mirror = cache.gdn_mirror(binding, prior.layer().get(), self.context)?;
        let buffer = self.state.take().ok_or(Error::IdentityMismatch)?;
        mirror.adopt_chunk(self.context, buffer, prior, cache)
    }
    pub(in crate::qwen_forward) fn finish_verification(
        mut self,
        seal: GdnChunkSeal,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight || self.verification.is_none() || self.verified_rows.len() != self.cursor {
            return Err(Error::IdentityMismatch);
        }
        seal.validate(&self.start, self.cursor)?;
        cache.retained_context(binding, self.context)?;
        self.return_verification_owners()?;
        self.valid = false;
        Ok(())
    }
    pub(in super::super) fn return_verification_owners(&mut self) -> Result<()> {
        let Some((workspace, _)) = self.verification.as_ref() else {
            return Ok(());
        };
        if self.state.is_none() || self.next.is_none() || self.initial.is_none() || self.guard.is_none() {
            self.failed.set(true);
            return Err(Error::IdentityMismatch);
        }
        let mut workspace = workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        workspace.return_layer(
            [
                self.state.take().ok_or(Error::IdentityMismatch)?,
                self.next.take().ok_or(Error::IdentityMismatch)?,
                self.initial.take().ok_or(Error::IdentityMismatch)?,
            ],
            self.guard.take().ok_or(Error::IdentityMismatch)?,
        )
    }
    pub(in super::super) fn cleanup(&mut self) -> Result<()> {
        self.valid = false;
        let queue_error = self.close_queue();
        if self.verification.is_some() && self.initial.is_some() {
            return self.cleanup_verification_owners();
        }
        let mut error = queue_error;
        if let Some(guard) = self.guard.take()
            && let Err(e) = guard.close()
        {
            self.failed.set(true);
            error.get_or_insert(driver_error(e));
        }
        for buffer in [self.state.take(), self.next.take()].into_iter().flatten() {
            if let Err(e) = buffer.release() {
                self.failed.set(true);
                error.get_or_insert(driver_error(e));
            }
        }
        error.map_or(Ok(()), Err)
    }
    fn close_queue(&mut self) -> Option<Error> {
        let mut queue_error = None;
        if let Some(queue) = self.queue.take()
            && let Err(e) = queue.close()
        {
            self.failed.set(true);
            queue_error = Some(driver_error(e));
        }
        queue_error
    }
    fn cleanup_verification_owners(&mut self) -> Result<()> {
        match self.return_verification_owners() {
            Ok(()) => Ok(()),
            Err(primary) => {
                self.failed.set(true);
                if let Some(guard) = self.guard.take() {
                    let _ = guard.close();
                }
                for buffer in [self.state.take(), self.next.take(), self.initial.take()].into_iter().flatten() {
                    let _ = buffer.release();
                }
                Err(primary)
            }
        }
    }
}
