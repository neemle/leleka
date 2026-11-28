//! The prompt-capacity constructor of the dense weight cache (prompt owners, workspaces and scratch sized for the
//! chunk capacity) and the pools that serve it: idle GDN finite guards, pooled GDN state buffers and the GDN
//! verification workspace.

use super::{
    Context, DenseWeightCache, DeviceBuffer, Error, GdnVerificationWorkspace, ModelBinding, QkScratch, Rc, RefCell,
    Result, RouterScratch, SlabPolicy, driver_error, startup_step,
};

impl<'ctx> DenseWeightCache<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_original_prompt_capacity(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        capacity: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidDimension);
        }
        // Actual weights and scalar/decode state remain model-lifetime owners.
        // Prompt payloads live in the Original aliased arena, so this factory
        // never allocates the legacy capacity-sized PLE/GDN/QSA row banks.
        let mut cache = startup_step("new_with_selected", Self::new_with_selected(binding, context, false))?;
        cache.native_prompt_capacity = capacity;
        let loaded = cache.load_prompt_owners(binding, context);
        if loaded.is_ok() {
            cache.report_dense_slabs();
        }
        match loaded {
            Ok(()) => Ok(cache),
            Err(primary) => {
                let _ = cache.close();
                Err(primary)
            }
        }
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn load_prompt_owners(&mut self, binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<()> {
        self.load_prompt_workspaces(context)?;
        self.load_prompt_scratch(context)?;
        startup_step("validate", self.validate(binding))
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn load_prompt_workspaces(&mut self, context: &'ctx Context<'ctx>) -> Result<()> {
        self.workspaces.native_batch_workspace = Some(RefCell::new(
            startup_step("native_batch_workspace", context.native_batch_workspace()).map_err(driver_error)?,
        ));
        self.workspaces.ple_queue =
            Some(RefCell::new(startup_step("ple_closed_queue", context.ple_closed_queue()).map_err(driver_error)?));
        self.workspaces.native_gdn_fused =
            Some(Rc::new(RefCell::new(startup_step("gdn_fused_t1", context.gdn_fused_t1()).map_err(driver_error)?)));
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn load_prompt_scratch(&mut self, context: &'ctx Context<'ctx>) -> Result<()> {
        self.workspaces.gdn_verification = Some(Rc::new(RefCell::new(startup_step(
            "gdn verification workspace",
            super::super::super::gdn::verification::Workspace::new(
                self.binding.clone(),
                context,
                self.mirror_failed.clone(),
            ),
        )?)));
        self.workspaces.gdn_qk_workspace = Some(Rc::new(startup_step(
            "gdn qk scratch",
            QkScratch::new(self.binding.clone(), context, self.mirror_failed.clone()),
        )?));
        self.workspaces.router_scratch = Some(RefCell::new(startup_step(
            "router scratch",
            RouterScratch::new(self.binding.clone(), context, self.mirror_failed.clone()),
        )?));
        self.workspaces.gr_batch_workspace = Some(RefCell::new(
            startup_step("gr_batch_inject_workspace", context.gr_batch_inject_workspace()).map_err(driver_error)?,
        ));
        self.gdn_four_borrow = true;
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn report_dense_slabs(&self) {
        let Some(slabs) = self.slabs.as_ref() else {
            return;
        };
        let stats = slabs.stats();
        eprintln!(
            "leleka-serve dense weights: {} buffers; {} slabs of {} MiB hold {} of them ({:.1} MiB), {} buffers \
             above {} MiB keep their own allocation ({:.1} MiB driver-estimated)",
            self.buffers.len(),
            stats.slabs,
            SlabPolicy::DENSE.slab_bytes >> 20,
            stats.carved,
            stats.carved_bytes as f64 / 1048576.0,
            stats.direct,
            SlabPolicy::DENSE.direct_above >> 20,
            stats.direct_bytes as f64 / 1048576.0,
        );
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_prompt_capacity(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<usize> {
        self.retained_context(binding, context)?;
        if self.workspaces.native_batch_workspace.is_none() || !(1..=8192).contains(&self.native_prompt_capacity) {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.native_prompt_capacity)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_prompt_transient_device_bytes(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<usize> {
        let capacity = self.native_prompt_capacity(binding, context)?;
        let gr = leleka_cuda_driver::GrNativeBatch::prompt_device_bytes(capacity).map_err(driver_error)?;
        let qsa = leleka_cuda_driver::QsaPromptIndexWorkspace::prompt_output_bytes(capacity).map_err(driver_error)?;
        gr.checked_add(qsa).ok_or(Error::Overflow)
    }
    /// An idle GDN next-state finite guard of this cache's Context, or a new one.
    pub(in crate::qwen_forward) fn take_gdn_guard(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<leleka_cuda_driver::GdnStateFiniteGuard<'ctx>> {
        let context = self.retained_context(binding, context)?;
        let idle = self.workspaces.gdn_guards.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.pop();
        match idle {
            Some(guard) if !guard.is_failed() => Ok(guard),
            Some(guard) => {
                let _ = guard.close();
                context.gdn_state_finite_guard().map_err(driver_error)
            }
            None => context.gdn_state_finite_guard().map_err(driver_error),
        }
    }
    /// A 3.1 MB GDN state buffer: an idle pooled one when `LELEKA_PREFILL_GDN_POOL` is on, else a fresh allocation.
    /// Contents are never assumed.
    pub(in crate::qwen_forward) fn take_gdn_scratch(
        &self,
        context: &'ctx Context<'ctx>,
        bytes: usize,
    ) -> Result<DeviceBuffer<'ctx>> {
        if super::super::super::gdn::pool_enabled(&self.settings) {
            let idle = self.workspaces.gdn_scratch.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.pop();
            if let Some(buffer) = idle {
                if buffer.len() == bytes {
                    return Ok(buffer);
                }
                buffer.release().map_err(driver_error)?;
            }
        }
        context.allocate(bytes).map_err(driver_error)
    }
    /// Give a GDN state buffer back: pooled (at most 4) when the switch is on, else released as before.
    pub(in crate::qwen_forward) fn return_gdn_scratch(&self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if super::super::super::gdn::pool_enabled(&self.settings) {
            let mut idle = self.workspaces.gdn_scratch.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if idle.len() < 4 {
                idle.push(buffer);
                return Ok(());
            }
        }
        buffer.release().map_err(driver_error)
    }
    /// Give a guard back after a clean use; a failed one is closed instead.
    pub(in crate::qwen_forward) fn return_gdn_guard(
        &self,
        guard: leleka_cuda_driver::GdnStateFiniteGuard<'ctx>,
    ) -> Result<()> {
        if guard.is_failed() {
            return guard.close().map_err(driver_error);
        }
        let mut idle = self.workspaces.gdn_guards.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if idle.len() >= 4 {
            drop(idle);
            return guard.close().map_err(driver_error);
        }
        idle.push(guard);
        Ok(())
    }
    pub(in crate::qwen_forward) fn has_gdn_verification_workspace(&self) -> bool {
        self.workspaces.gdn_verification.is_some()
    }
    pub(in crate::qwen_forward) fn gdn_verification_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<GdnVerificationWorkspace<'ctx>>> {
        self.retained_context(binding, context)?;
        if self.mirror_failed.get() {
            return Err(Error::CudaExecution);
        }
        Ok(self.workspaces.gdn_verification.clone())
    }
}
