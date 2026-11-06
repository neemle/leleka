//! Moved out of the parent module by STRA-338: impl MoeWeightCache (10).

#[allow(unused_imports)]
use super::*;

impl<'ctx> MoeWeightCache<'ctx> {
    pub(crate) fn close(mut self) -> Result<()> {
        let mut failed = self.failed.get();
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.original_copy_schedule.take() {
            failed |= owner.close().is_err();
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.original_prompt_device.take() {
            failed |= owner.close().is_err();
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.original_finite_experts = [0; 48 * 512 / 64];
            self.original_span_cache = (0, Vec::new());
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(bank) = self.original_expert_bank.take() {
            failed |= match Rc::try_unwrap(bank) {
                Ok(bank) => bank.close().is_err(),
                Err(bank) => {
                    drop(bank);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.ephemeral_routed.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.into_inner().close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.routed_outputs.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(adaptive) = self.adaptive.take() {
            failed |= adaptive.close().is_err();
        }
        if let Some(owner) = self.mtp_input_workspace.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        if let Some(owner) = self.routed_resident.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        if let Some(owner) = self.routed_workspace.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        if let Some(owner) = self.routed_finite.take() {
            failed |= match Rc::try_unwrap(owner) {
                Ok(owner) => owner.close().is_err(),
                Err(owner) => {
                    drop(owner);
                    true
                }
            };
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = self.native_prefill.take() {
            failed |= owner.into_inner().close().is_err();
        }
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
        // No more lookup/publication is possible during consuming teardown.
        // Drop metadata before draining every actual weight owner.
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
        if failed { Err(Error::CudaExecution) } else { Ok(()) }
    }
}
