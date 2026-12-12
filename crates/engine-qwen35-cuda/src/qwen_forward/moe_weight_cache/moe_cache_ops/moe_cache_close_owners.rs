//! Consuming teardown of the MoE cache: closes the Original owners, shared owners, workspaces and every encoded
//! weight in a fixed order, keeps the first error and counts an owner still held elsewhere as a failed close.

use super::{Error, MoeWeightCache, Rc, Result};

/// A shared owner closes only when this cache holds its last reference; any other holder counts as a failed close.
fn close_shared<T>(owner: Rc<T>, close: impl FnOnce(T) -> bool) -> bool {
    match Rc::try_unwrap(owner) {
        Ok(owner) => close(owner),
        Err(owner) => {
            drop(owner);
            true
        }
    }
}

impl<'ctx> MoeWeightCache<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn close_original_owners(&mut self) -> bool {
        let mut failed = false;
        if let Some(owner) = self.original_copy_schedule.take() {
            failed |= owner.close().is_err();
        }
        if let Some(owner) = self.original_prompt_device.take() {
            failed |= owner.close().is_err();
        }
        self.original_finite_experts = [0; crate::qwen_forward::moe_weight_cache::FINITE_EXPERT_WORDS];
        self.original_span_cache = (0, Vec::new());
        if let Some(bank) = self.original_expert_bank.take() {
            failed |= close_shared(bank, |bank| bank.close().is_err());
        }
        if let Some(owner) = self.ephemeral_routed.take() {
            failed |= close_shared(owner, |owner| owner.into_inner().close().is_err());
        }
        if let Some(owner) = self.routed_outputs.take() {
            failed |= close_shared(owner, |owner| owner.close().is_err());
        }
        if let Some(adaptive) = self.adaptive.take() {
            failed |= adaptive.close().is_err();
        }
        failed
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn close_original_owners(&mut self) -> bool {
        false
    }
    fn close_shared_owners(&mut self) -> bool {
        let mut failed = false;
        if let Some(owner) = self.mtp_input_workspace.take() {
            failed |= close_shared(owner, |owner| owner.close().is_err());
        }
        if let Some(owner) = self.routed_resident.take() {
            failed |= close_shared(owner, |owner| owner.close().is_err());
        }
        if let Some(owner) = self.routed_workspace.take() {
            failed |= close_shared(owner, |owner| owner.close().is_err());
        }
        if let Some(owner) = self.routed_finite.take() {
            failed |= close_shared(owner, |owner| owner.close().is_err());
        }
        failed
    }
    fn close_workspaces(&mut self) -> bool {
        let mut failed = false;
        if let Some(workspace) = self.target_shared.take() {
            failed |= workspace.close().is_err();
        }
        if let Some(workspace) = self.mtp_experts.get_mut().take() {
            failed |= workspace.close().is_err();
        }
        if let Some(ring) = self.mtp_kv.get_mut().take() {
            failed |= ring.close().is_err();
        }
        if let Some(workspace) = self.mmq_workspace.take() {
            failed |= workspace.close().is_err();
        }
        failed
    }
    /// No more lookup/publication is possible during consuming teardown.
    /// Drop metadata before draining every actual weight owner.
    fn drain_weights(&mut self) -> bool {
        let mut failed = false;
        drop(self.lru.take());
        for (_, entry) in self.main.drain() {
            failed |= entry.weight.close().is_err();
        }
        for entry in self.dense.drain(..) {
            // Captured graphs retain genuine immutable allocations. Releasing
            // this cache's reference cannot free a graph's live weight bank.
            if let Ok(buffer) = Rc::try_unwrap(entry.buffer) {
                failed |= buffer.release().is_err();
            }
        }
        if let Some(bank) = self.bank.take() {
            if let Ok(bank) = Rc::try_unwrap(bank) {
                failed |= bank.release().is_err();
            }
        }
        failed
    }
    pub(crate) fn close(mut self) -> Result<()> {
        let mut failed = self.failed.get();
        failed |= self.close_original_owners();
        failed |= self.close_shared_owners();
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_prefill.take() {
            failed |= owner.into_inner().close().is_err();
        }
        failed |= self.close_workspaces();
        failed |= self.drain_weights();
        if failed { Err(Error::CudaExecution) } else { Ok(()) }
    }
}
