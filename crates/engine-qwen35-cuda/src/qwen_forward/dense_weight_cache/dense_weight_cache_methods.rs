//! The `impl DenseWeightCache` blocks by responsibility: constructors, eager layer load, matrix registration, PLE and
//! verifier weight views, prompt and GDN scratch, GDN/QSA workspaces, buffers and close. Shared imports live here.

use super::{
    ALL_MIRROR_BYTES, BoundLayerKind, Cell, Context, DenseCacheCounters, DenseWeightCache, DeviceBuffer, DeviceRef,
    Error, GdnInputLease, GdnInputScratch, GdnMatrixKind, GdnMatrixRole, GdnResident, GdnStateMirror,
    GdnVerificationWorkspace, GrBatchInjectWorkspace, GrResident, GrRole, GrScratch, ModelBinding,
    OriginalVerifyGdnProjections, OriginalVerifyGdnWeights, OriginalVerifyGeometry, OriginalVerifyNativeMatrix,
    OriginalVerifyProjBinding, OriginalVerifyQsaProjections, PleMatrixRole, PleResident, PleWeights, QkScratch,
    QsaAttentionScratch, QsaIndexKeyCache, QsaInputLease, QsaInputScratch, QsaMatrixKind, QsaMatrixRole, QsaResident,
    QsaSelectedCache, QsaSelectionRequest, RESERVE, Rc, RefCell, RefMut, Result, RouterLease, RouterScratch,
    SlabAllocator, SlabPolicy, Workspaces, binding_error, dense_slab_policy, driver_error, startup_step,
};

mod dense_cache_buffers_and_close;
mod dense_cache_eager_layer_load;
mod dense_cache_gdn_qsa_workspaces;
mod dense_cache_matrix_registration;
mod dense_cache_ple_and_verify_weights;
mod dense_cache_prompt_and_gdn_scratch;
mod dense_weight_cache_constructors;
