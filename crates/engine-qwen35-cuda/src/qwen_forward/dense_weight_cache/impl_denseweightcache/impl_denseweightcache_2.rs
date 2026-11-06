//! Moved out of the parent module by STRA-338: impl DenseWeightCache.

#[allow(unused_imports)]
use super::*;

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
            Ok(slot) => result.router_scratch = Some(RefCell::new(slot)),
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
            Ok(slot) => result.gr_batch_workspace = Some(RefCell::new(slot)),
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
            Ok(slot) => result.gdn_qk_workspace = Some(Rc::new(slot)),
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
        match QsaAttentionScratch::new_experimental(binding, context, result.mirror_failed.clone()) {
            Ok(slot) => {
                if slot.allocated_bytes() != super::super::super::qsa_attention::attention_scratch::SCRATCH_BYTES {
                    let _ = slot.close();
                    let _ = result.close();
                    return Err(Error::InvalidDimension);
                }
                result.qsa_attention_workspace = Some(RefCell::new(slot));
            }
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        // This selected actor eagerly owns the actual PLE queue before any
        // expert cache budget is admitted. Default actors retain their path.
        match context.ple_closed_queue() {
            Ok(queue) => result.ple_queue = Some(RefCell::new(queue)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        // Literal prefill GEMM has one model-lifetime vendor handle, stream and
        // actual 32 MiB workspace. Each producer releases its exclusive loan
        // after completion; a row bank never carries it across attention.
        match context.native_batch_workspace() {
            Ok(workspace) => result.native_batch_workspace = Some(RefCell::new(workspace)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        // Original selected mode17 profile has STRATA_PREFILL_BF16X2 absent.
        // HighOnly is explicit. Hi+Lo is a separately qualified load profile.
        match if capacity == 64 {
            context.ple_batch_queue(leleka_cuda_driver::PleBf16Mode::HighOnly)
        } else {
            context.ple_batch_queue_for_prompt(leleka_cuda_driver::PleBf16Mode::HighOnly, capacity)
        } {
            Ok(queue) => result.ple_batch_queue = Some(RefCell::new(queue)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        match if capacity == 64 {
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
        } {
            Ok(resources) => result.gdn_batch_resources = Some(RefCell::new(resources)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        match if capacity == 64 {
            context.qsa_native_batch_workspace(leleka_cuda_driver::QsaNativePacking::HighOnly)
        } else {
            context.qsa_native_batch_workspace_for_prompt(leleka_cuda_driver::QsaNativePacking::HighOnly, capacity)
        } {
            Ok(owner) => result.qsa_native_workspace = Some(RefCell::new(owner)),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        match if capacity == 64 {
            super::super::super::qsa_native_resources::NativeQsaResources::new(context, result.mirror_failed.clone())
        } else {
            super::super::super::qsa_native_resources::NativeQsaResources::new_for_prompt(
                context,
                result.mirror_failed.clone(),
                capacity,
            )
        } {
            Ok(owner) => result.native_qsa = Some(RefCell::new(owner)),
            Err(primary) => {
                let _ = result.close();
                return Err(primary);
            }
        }
        // The selected native target and verification journal share one actual
        // closed fused program owner, charged before any routed PrefixPlan.
        match context.gdn_fused_t1() {
            Ok(owner) => result.native_gdn_fused = Some(Rc::new(RefCell::new(owner))),
            Err(error) => {
                let primary = driver_error(error);
                let _ = result.close();
                return Err(primary);
            }
        }
        // Actual scratch, mapped/canonical KV ledger and exact64 banks are eager before routed PrefixPlan.
        Ok(result)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn native_qsa(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<std::cell::RefMut<'_, super::super::super::qsa_native_resources::NativeQsaResources<'ctx>>> {
        self.retained_context(binding, context)?;
        let resource = self.native_qsa.as_ref().ok_or(Error::IdentityMismatch)?;
        let owner = resource.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        owner.validate(context)?;
        Ok(owner)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn has_native_qsa(&self) -> bool {
        self.native_qsa.is_some()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_gdn_fused(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>> {
        self.retained_context(binding, context)?;
        let owner = self.native_gdn_fused.as_ref().ok_or(Error::IdentityMismatch)?;
        if owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.is_failed() {
            self.mirror_failed.set(true);
            return Err(Error::CudaExecution);
        }
        Ok(owner.clone())
    }
    pub(in super::super::super) fn qsa_attention_workspace(&self) -> Option<&RefCell<QsaAttentionScratch<'ctx>>> {
        self.qsa_attention_workspace.as_ref()
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_retained_scratch_witness(&self) -> Result<(usize, u64)> {
        let qk = self.gdn_qk_workspace.as_ref().ok_or(Error::IdentityMismatch)?.test_slot_bytes()?;
        let qsa = self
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
            Ok(workspace) => cache.gdn_verification = Some(Rc::new(RefCell::new(workspace))),
            Err(primary) => {
                let _ = cache.close();
                return Err(primary);
            }
        }
        Ok(cache)
    }
}
