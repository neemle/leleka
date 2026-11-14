//! The lazily created workspaces of the dense weight cache (GDN, QSA, GR and router scratch, idle guards and pooled
//! GDN state buffers), all empty at construction and filled on first use. The fields are declared in the order the
//! cache drops them, so the drop order is unchanged.

use super::{
    DeviceBuffer, GdnInputScratch, GrBatchInjectWorkspace, GrScratch, QkScratch, QsaAttentionScratch, QsaIndexKeyCache,
    QsaInputScratch, QsaSelectedCache, Rc, RefCell, RouterScratch,
};
#[cfg(test)]
use super::Cell;

/// Every scratch owner of the cache that starts empty (`None` or an empty list) and is filled on first use.
#[derive(Default)]
pub(super) struct Workspaces<'ctx> {
    pub(super) gdn_input: Option<RefCell<GdnInputScratch<'ctx>>>,
    pub(super) gdn_qk_workspace: Option<Rc<QkScratch<'ctx>>>,
    pub(super) qsa_attention_workspace: Option<RefCell<QsaAttentionScratch<'ctx>>>,
    pub(super) gdn_verification: Option<Rc<RefCell<super::super::gdn::verification::Workspace<'ctx>>>>,
    /// Idle GDN next-state finite guards (each owns a loaded module and a status word): a prompt chunk's GDN
    /// layer borrows one and gives it back, instead of loading the module once per layer and chunk.
    pub(super) gdn_guards: RefCell<Vec<leleka_cuda_driver::GdnStateFiniteGuard<'ctx>>>,
    /// Idle 3.1 MB GDN state buffers (`LELEKA_PREFILL_GDN_POOL`): the chunk device's ping-pong scratch and the mirror's
    /// spare used to be a cuMemAlloc / cuMemFree pair each per GDN layer and chunk (4 driver calls x 36 layers, each
    /// free a device-wide synchronization).
    pub(super) gdn_scratch: RefCell<Vec<DeviceBuffer<'ctx>>>,
    pub(super) gr_scratch: Option<RefCell<GrScratch<'ctx>>>,
    pub(super) qsa_input: Option<RefCell<QsaInputScratch<'ctx>>>,
    pub(super) qsa_keys: Option<RefCell<QsaIndexKeyCache<'ctx>>>,
    pub(super) qsa_selected: Option<RefCell<QsaSelectedCache<'ctx>>>,
    pub(super) router_scratch: Option<RefCell<RouterScratch<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) gr_batch_workspace: Option<RefCell<GrBatchInjectWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) ple_queue: Option<RefCell<leleka_cuda_driver::PleClosedQueue<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) native_batch_workspace: Option<RefCell<leleka_cuda_driver::NativeBatchWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) ple_batch_queue: Option<RefCell<leleka_cuda_driver::PleBatchQueue<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) gdn_batch_resources: Option<RefCell<super::super::gdn::prefill_batch::GdnBatchResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) qsa_native_workspace: Option<RefCell<leleka_cuda_driver::QsaNativeBatchWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) native_qsa: Option<RefCell<super::super::qsa_native_resources::NativeQsaResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) native_gdn_fused: Option<Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) gr_batch_completed: Cell<u64>,
}
