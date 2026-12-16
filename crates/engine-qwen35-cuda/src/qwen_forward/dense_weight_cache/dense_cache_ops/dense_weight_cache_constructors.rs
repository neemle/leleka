//! The named constructors of the dense weight cache, from the plain cache up to the selected router, GR batch, QK,
//! attention and MTP journal variants, and the attachment of the prompt owners, queues and native QSA resources.

use super::{
    Context, DenseWeightCache, Error, ModelBinding, QkScratch, QsaAttentionScratch, Rc, RefCell, Result, RouterScratch,
    driver_error,
};

impl<'ctx> DenseWeightCache<'ctx> {
    pub(crate) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_with_selected(binding, context, false)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_with_selected(binding, context, true)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let mut result = Self::new_qsa_selected(binding, context)?;
        match RouterScratch::new(result.binding.clone(), context, result.mirror_failed.clone()) {
            Ok(slot) => result.workspaces.router_scratch = Some(RefCell::new(slot)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        result.gdn_four_borrow = true;
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut result = Self::new_qsa_selected_router(binding, context)?;
        match context.gr_batch_inject_workspace() {
            Ok(slot) => result.workspaces.gr_batch_workspace = Some(RefCell::new(slot)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch_qk(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut result = Self::new_qsa_selected_router_gr_batch(binding, context)?;
        match QkScratch::new(result.binding.clone(), context, result.mirror_failed.clone()) {
            Ok(slot) => result.workspaces.gdn_qk_workspace = Some(Rc::new(slot)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        // Caller creates its real PrefixPlan/preload only AFTER this factory.
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch_qk_attention(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Self::new_attention_capacity(binding, context, 64)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn new_attention_capacity(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        capacity: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidDimension);
        }
        let mut result = Self::new_qsa_selected_router_gr_batch_qk(binding, context)?;
        result.native_prompt_capacity = capacity;
        if let Err(primary) = result.attach_prompt_owners(binding, context, capacity) {
            let _ = result.close();
            return Err(primary);
        }
        // Actual scratch, mapped/canonical KV ledger and exact64 banks are eager before routed PrefixPlan.
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attach_prompt_owners(
        &mut self,
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        capacity: usize,
    ) -> Result<()> {
        let slot = QsaAttentionScratch::new_experimental(binding, context, self.mirror_failed.clone())?;
        if slot.allocated_bytes() != super::super::super::qsa_attention::attention_scratch::SCRATCH_BYTES {
            let _ = slot.close();
            return Err(Error::InvalidDimension);
        }
        self.workspaces.qsa_attention_workspace = Some(RefCell::new(slot));
        self.attach_prompt_queues(context, capacity)?;
        self.attach_prompt_resources(context, capacity)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attach_prompt_queues(&mut self, context: &'ctx Context<'ctx>, capacity: usize) -> Result<()> {
        // This selected actor eagerly owns the actual PLE queue before any
        // expert cache budget is admitted. Default actors retain their path.
        self.workspaces.ple_queue = Some(RefCell::new(context.ple_closed_queue().map_err(driver_error)?));
        // Literal prefill GEMM has one model-lifetime vendor handle, stream and
        // actual 32 MiB workspace. Each producer releases its exclusive loan
        // after completion; a row bank never carries it across attention.
        self.workspaces.native_batch_workspace =
            Some(RefCell::new(context.native_batch_workspace().map_err(driver_error)?));
        // Original selected mode17 profile has STRATA_PREFILL_BF16X2 absent.
        // HighOnly is explicit. Hi+Lo is a separately qualified load profile.
        let queue = if capacity == 64 {
            context.ple_batch_queue(leleka_cuda_driver::PleBf16Mode::HighOnly)
        } else {
            context.ple_batch_queue_for_prompt(leleka_cuda_driver::PleBf16Mode::HighOnly, capacity)
        }
        .map_err(driver_error)?;
        self.workspaces.ple_batch_queue = Some(RefCell::new(queue));
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attach_prompt_resources(&mut self, context: &'ctx Context<'ctx>, capacity: usize) -> Result<()> {
        let resources = if capacity == 64 {
            super::super::super::gdn::prefill_batch::GdnBatchResources::new(
                context,
                super::super::super::gdn::prefill_batch::Bf16Profile::HighOnly,
            )
        } else {
            super::super::super::gdn::prefill_batch::GdnBatchResources::new_for_prompt(
                context,
                super::super::super::gdn::prefill_batch::Bf16Profile::HighOnly,
                capacity,
            )
        }?;
        self.workspaces.gdn_batch_resources = Some(RefCell::new(resources));
        let owner = if capacity == 64 {
            context.qsa_native_batch_workspace(leleka_cuda_driver::QsaNativePacking::HighOnly)
        } else {
            context.qsa_native_batch_workspace_for_prompt(leleka_cuda_driver::QsaNativePacking::HighOnly, capacity)
        }
        .map_err(driver_error)?;
        self.workspaces.qsa_native_workspace = Some(RefCell::new(owner));
        self.attach_native_qsa_resources(context, capacity)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attach_native_qsa_resources(&mut self, context: &'ctx Context<'ctx>, capacity: usize) -> Result<()> {
        let owner = if capacity == 64 {
            super::super::super::qsa_native_resources::NativeQsaResources::new(context, self.mirror_failed.clone())
        } else {
            super::super::super::qsa_native_resources::NativeQsaResources::new_for_prompt(
                context,
                self.mirror_failed.clone(),
                capacity,
            )
        }?;
        self.workspaces.native_qsa = Some(RefCell::new(owner));
        // The selected native target and verification journal share one actual
        // closed fused program owner, charged before any routed PrefixPlan.
        self.workspaces.native_gdn_fused = Some(Rc::new(RefCell::new(context.gdn_fused_t1().map_err(driver_error)?)));
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn native_qsa(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<std::cell::RefMut<'_, super::super::super::qsa_native_resources::NativeQsaResources<'ctx>>> {
        self.retained_context(binding, context)?;
        let resource = self.workspaces.native_qsa.as_ref().ok_or(Error::IdentityMismatch)?;
        let owner = resource.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        owner.validate(context)?;
        Ok(owner)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn has_native_qsa(&self) -> bool {
        self.workspaces.native_qsa.is_some()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_gdn_fused(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>> {
        self.retained_context(binding, context)?;
        let owner = self.workspaces.native_gdn_fused.as_ref().ok_or(Error::IdentityMismatch)?;
        if owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.is_failed() {
            self.mirror_failed.set(true);
            return Err(Error::CudaExecution);
        }
        Ok(owner.clone())
    }
    pub(in super::super::super) fn qsa_attention_workspace(&self) -> Option<&RefCell<QsaAttentionScratch<'ctx>>> {
        self.workspaces.qsa_attention_workspace.as_ref()
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_retained_scratch_witness(&self) -> Result<(usize, u64)> {
        let qk = self.workspaces.gdn_qk_workspace.as_ref().ok_or(Error::IdentityMismatch)?.test_slot_bytes()?;
        let qsa = self
            .workspaces
            .qsa_attention_workspace
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        Ok((qk.checked_add(qsa.allocated_bytes()).ok_or(Error::Overflow)?, qsa.completed_rows()))
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let mut cache = Self::new_qsa_selected_router_gr_batch_qk_attention(binding, context)?;
        match super::super::super::gdn::verification::Workspace::new(
            cache.binding.clone(),
            context,
            cache.mirror_failed.clone(),
        ) {
            Ok(workspace) => cache.workspaces.gdn_verification = Some(Rc::new(RefCell::new(workspace))),
            Err(primary) => {
                let _ = cache.close();
                return Err(primary);
            }
        }
        Ok(cache)
    }
}
