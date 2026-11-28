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
use crate::model_binding::weight_binding::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, GrWeights, ModelBinding,
    PleMatrixRole, PleWeights, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::GrBatchInjectWorkspace;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::OriginalVerifyGdnWeights;
use leleka_cuda_driver::{Context, DeviceBuffer, DeviceRef, SlabAllocator, SlabPolicy};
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
mod original_verify_weights;
#[derive(Clone, Copy, Default)]
pub(crate) struct DenseCacheCounters {
    pub hits: u64,
    pub matrices: u64,
    pub read_bytes: u64,
    pub upload_bytes: u64,
}
/// What a resident-key selection scores: the candidate prior whose keys are searched, the index query vector and the
/// token position being selected for.
#[derive(Clone, Copy)]
pub(super) struct QsaSelectionRequest<'a> {
    pub(super) candidate: &'a QsaPrior,
    pub(super) index_query: &'a [f32],
    pub(super) position: u32,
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
    modules: Option<super::chunk_module_owners::ChunkModules<'ctx>>,
    binding: BindingIdentity,
    /// The operator settings of the binding the cache is made for (the GDN scratch pool switch).
    settings: std::sync::Arc<crate::settings::Settings>,
    owner: Rc<()>,
    context: &'ctx Context<'ctx>,
    /// Every resident weight, in `add` order. Small ones are sub-ranges of 64 MiB slabs (`dense_slab_policy`): the
    /// driver rounds each separate allocation above 1 MiB up to 2 MiB, which took 688 MiB for about 700 buffers.
    buffers: Vec<DeviceRef<'ctx>>,
    slabs: Option<SlabAllocator<'ctx>>,
    gdn: Vec<Option<GdnResident>>,
    gdn_mirrors: Vec<Option<RefCell<GdnStateMirror<'ctx>>>>,
    mirror_failed: Rc<Cell<bool>>,
    gdn_four_borrow: bool,
    workspaces: Workspaces<'ctx>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_prompt_capacity: usize,
    qsa: Vec<Option<QsaResident>>,
    gr: Vec<GrResident>,
    router: Vec<usize>,
    ple: Option<PleResident>,
    counters: Cell<DenseCacheCounters>,
}

mod dense_slab_policy;
mod workspaces;
use workspaces::Workspaces;
mod dense_cache_ops;
use dense_slab_policy::dense_slab_policy;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use dense_slab_policy::startup_step;
