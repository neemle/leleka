//! Actor-owned immutable selected-model weights. Numeric session state is separate.
use super::contract::{Error, Result};
use super::gdn::{ALL_MIRROR_BYTES, GdnStateMirror};
use super::gdn::{GdnInputLease, GdnInputScratch, QkScratch};
use super::gr::GrScratch;
use super::qsa_attention::attention_scratch::QsaAttentionScratch;
use super::qsa_index::{QsaIndexKeyCache, QsaPrior, QsaSelectedCache};
use super::qsa_index::{QsaInputLease, QsaInputScratch};
use super::qsa_index::{binding_error, driver_error};
use super::router_scratch::{RouterLease, RouterScratch};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, GrWeights, ModelBinding,
    PleMatrixRole, PleWeights, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::GrBatchInjectWorkspace;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::OriginalVerifyGdnWeights;
use leleka_cuda_driver::{Context, DeviceBuffer, DeviceSlice, SlabAllocator, SlabPolicy};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::{
    OriginalVerifyGdnProjections, OriginalVerifyGeometry, OriginalVerifyNativeMatrix, OriginalVerifyProjBinding,
    OriginalVerifyQsaProjections,
};
use std::{
    cell::{Cell, RefCell, RefMut},
    rc::Rc,
};
const RESERVE: usize = 128 * 1024 * 1024;
// Verifier-window GR/PLE and QSA weight bindings over this cache's own allocations.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "dense_original_verify.rs"]
mod original_verify_weights;
#[derive(Clone, Copy, Default)]
pub(crate) struct DenseCacheCounters {
    pub hits: u64,
    pub matrices: u64,
    pub read_bytes: u64,
    pub upload_bytes: u64,
}
pub(super) struct GdnResident {
    owner: Rc<()>,
    pub weights: Rc<GdnWeights>,
    matrices: [(usize, GdnMatrixKind); 5],
    aux: [usize; 4],
}
pub(super) struct QsaResident {
    owner: Rc<()>,
    pub weights: Rc<QsaWeights>,
    matrices: [(usize, QsaMatrixKind); 6],
    norms: [usize; 4],
}
pub(super) struct GrResident {
    owner: Rc<()>,
    pub weights: Rc<GrWeights>,
    buffers: [Option<usize>; 4],
}
pub(super) struct PleResident {
    owner: Rc<()>,
    pub weights: Rc<PleWeights>,
    key: usize,
    value: usize,
    aux: [usize; 4],
}
type GdnVerificationWorkspace<'ctx> = Rc<RefCell<super::gdn::verification::Workspace<'ctx>>>;
pub(crate) struct DenseWeightCache<'ctx> {
    modules: Option<super::chunk_modules::ChunkModules<'ctx>>,
    binding: BindingIdentity,
    owner: Rc<()>,
    context: &'ctx Context<'ctx>,
    /// Every resident weight, in `add` order. Small ones are sub-ranges of 64 MiB slabs (`dense_slab_policy`): the
    /// driver rounds each separate allocation above 1 MiB up to 2 MiB, which took 688 MiB for about 700 buffers.
    buffers: Vec<DeviceSlice<'ctx>>,
    slabs: Option<SlabAllocator<'ctx>>,
    gdn: Vec<Option<GdnResident>>,
    gdn_mirrors: Vec<Option<RefCell<GdnStateMirror<'ctx>>>>,
    mirror_failed: Rc<Cell<bool>>,
    gdn_four_borrow: bool,
    gdn_input: Option<RefCell<GdnInputScratch<'ctx>>>,
    gdn_qk_workspace: Option<Rc<QkScratch<'ctx>>>,
    qsa_attention_workspace: Option<RefCell<QsaAttentionScratch<'ctx>>>,
    gdn_verification: Option<Rc<RefCell<super::gdn::verification::Workspace<'ctx>>>>,
    /// Idle GDN next-state finite guards (each owns a loaded module and a status word): a prompt chunk's GDN
    /// layer borrows one and gives it back, instead of loading the module once per layer and chunk.
    gdn_guards: RefCell<Vec<leleka_cuda_driver::GdnStateFiniteGuard<'ctx>>>,
    /// Idle 3.1 MB GDN state buffers (`LELEKA_PREFILL_GDN_POOL`): the chunk device's ping-pong scratch and the mirror's
    /// spare used to be a cuMemAlloc / cuMemFree pair each per GDN layer and chunk (4 driver calls x 36 layers, each
    /// free a device-wide synchronization).
    gdn_scratch: RefCell<Vec<DeviceBuffer<'ctx>>>,
    gr_scratch: Option<RefCell<GrScratch<'ctx>>>,
    qsa_input: Option<RefCell<QsaInputScratch<'ctx>>>,
    qsa_keys: Option<RefCell<QsaIndexKeyCache<'ctx>>>,
    qsa_selected: Option<RefCell<QsaSelectedCache<'ctx>>>,
    router_scratch: Option<RefCell<RouterScratch<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gr_batch_workspace: Option<RefCell<GrBatchInjectWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    ple_queue: Option<RefCell<leleka_cuda_driver::PleClosedQueue<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_prompt_capacity: usize,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_batch_workspace: Option<RefCell<leleka_cuda_driver::NativeBatchWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    ple_batch_queue: Option<RefCell<leleka_cuda_driver::PleBatchQueue<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gdn_batch_resources: Option<RefCell<super::gdn::prefill_batch::GdnBatchResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    qsa_native_workspace: Option<RefCell<leleka_cuda_driver::QsaNativeBatchWorkspace<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_qsa: Option<RefCell<super::qsa_native_resources::NativeQsaResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_gdn_fused: Option<Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    gr_batch_completed: Cell<u64>,
    qsa: Vec<Option<QsaResident>>,
    gr: Vec<GrResident>,
    router: Vec<usize>,
    ple: Option<PleResident>,
    counters: Cell<DenseCacheCounters>,
}

mod dense_slab_policy_fn;
mod impl_denseweightcache;
#[allow(unused_imports)]
use dense_slab_policy_fn::dense_slab_policy;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use dense_slab_policy_fn::startup_step;
