//! The two CUDA modules of the chunked prefill (the Q6 layer columns and the GR batch), each created on first use
//! and released together. Actor-local; no request or recurrent state.
use super::contract::{Error, Result};
use super::qsa_index::driver_error;
use leleka_cuda_driver::Context;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use std::cell::{RefCell, RefMut};
use std::{cell::Cell, rc::Rc};

pub(super) struct ChunkModules<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    q6: RefCell<Option<leleka_cuda_driver::q6_layer_preview::Batch<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gr: RefCell<Option<leleka_cuda_driver::GrBatchModule<'ctx>>>,
}
impl<'ctx> ChunkModules<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Self {
        Self {
            context,
            failed,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            q6: RefCell::new(None),
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gr: RefCell::new(None),
        }
    }
    pub(super) fn failure_flag(&self) -> &Rc<Cell<bool>> {
        &self.failed
    }
    fn check(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if self.failed.get() || context.is_poisoned() {
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=chunk-module-check shared_failed={} context_poisoned={} allocated={} budget={}",
                self.failed.get(),
                context.is_poisoned(),
                context.allocated_bytes(),
                context.budget_bytes()
            );
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn q6(
        &self,
        context: &Context<'_>,
    ) -> Result<RefMut<'_, leleka_cuda_driver::q6_layer_preview::Batch<'ctx>>> {
        self.check(context)?;
        let mut slot = self.q6.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if slot.is_none() {
            match leleka_cuda_driver::q6_layer_preview::Batch::new(self.context) {
                Ok(module) => *slot = Some(module),
                Err(error) => {
                    #[cfg(test)]
                    eprintln!(
                        "PUBLIC CUDA stage=q6-module-new allocated={} budget={} shared_failed={} \
                         context_poisoned={} error={error:?}",
                        self.context.allocated_bytes(),
                        self.context.budget_bytes(),
                        self.failed.get(),
                        self.context.is_poisoned()
                    );
                    self.failed.set(true);
                    return Err(driver_error(error));
                }
            }
        }
        RefMut::filter_map(slot, Option::as_mut).map_err(|_| Error::IdentityMismatch)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn gr(&self, context: &Context<'_>) -> Result<RefMut<'_, leleka_cuda_driver::GrBatchModule<'ctx>>> {
        self.check(context)?;
        let mut slot = self.gr.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if slot.is_none() {
            match leleka_cuda_driver::GrBatchModule::new(self.context) {
                Ok(module) => *slot = Some(module),
                Err(error) => {
                    #[cfg(test)]
                    eprintln!(
                        "PUBLIC CUDA stage=gr-module-new allocated={} budget={} shared_failed={} \
                         context_poisoned={} error={error:?}",
                        self.context.allocated_bytes(),
                        self.context.budget_bytes(),
                        self.failed.get(),
                        self.context.is_poisoned()
                    );
                    self.failed.set(true);
                    return Err(driver_error(error));
                }
            }
        }
        RefMut::filter_map(slot, Option::as_mut).map_err(|_| Error::IdentityMismatch)
    }
    fn release(&mut self) -> Result<()> {
        let mut failure = None;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            if let Some(module) = self.q6.get_mut().take()
                && let Err(error) = module.close()
            {
                self.failed.set(true);
                failure.get_or_insert(driver_error(error));
            }
            if let Some(module) = self.gr.get_mut().take()
                && let Err(error) = module.close()
            {
                self.failed.set(true);
                failure.get_or_insert(driver_error(error));
            }
        }
        failure.map_or(Ok(()), Err)
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.release()
    }
}
impl Drop for ChunkModules<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
