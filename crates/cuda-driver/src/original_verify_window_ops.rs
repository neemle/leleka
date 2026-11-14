//! Concrete producer set of the literal Verifier window (child of
//! `original_verify`). It binds the recorder (`window_record`) to the genuine
//! owners and sealed kernels, producer by producer:
//!
//! * the verify module (token/step copies, embedding broadcast, ring waits, plan
//!   copy, PCIe blob staging, CPU-row copy, doorbell, GPU stamps),
//! * the retained GDN journal (conv / alpha-beta / recurrence) and QSA journal
//!   (tail snapshot and indexer append over the twelve resident images),
//! * the native embedding rows and the native head rows (`capture_head_greedy`),
//! * `Planner` (`original_verify_window_planner.rs`), which plans every other
//!   Strata call of `record_window` as launches of SEALED PTX assets: hc read,
//!   q8_1 quantization and native MMVQ projections (`proj`), QSA K/V append, norm/RoPE,
//!   scores/top-k, KV resolve, decode attention and gate (`qsa`), router, shared expert,
//!   routed expert groups, hit add and combine (`moe`), final residual write, head
//!   mixing and PLE layer 1 (`gr`).
//!
//! Nothing here substitutes prompt-GEMM or per-token arithmetic. What cannot run is
//! refused by name: a family whose weights are not attached refuses with
//! `Original verifier producer unbound: <producer>: ... not attached`, a producer
//! whose policy variant has no genuine kernel refuses with `... producer unavailable:
//! <producer>: <why>`, and a kernel asset that is not sealed refuses the whole window
//! BEFORE capture with `... asset unsealed: <file> (<what>)` (`unsealed_window_assets`
//! lists them). A partially bound window can therefore never be recorded or replayed.
use super::chain;
use super::gr::{self, GrConfig, OriginalVerifyGrBinding};
use super::kernels::{A, AssetSpec, Launch, LaunchExtent};
use super::moe::{self, MoeLayerAddrs, OriginalVerifyExpertFormats, OriginalVerifyMoeBinding};
use super::planner::{Planner, WindowWeights};
use super::proj::{self, GdnProjectionAddrs, OriginalVerifyProjBinding, QsaProjectionAddrs};
use super::qsa::{self, OriginalVerifyQsaBinding, OriginalVerifyQsaKvBinding, QsaLayerAddrs, QsaRope};
use super::sm120;
use super::window_plan::{PlanLayout, WINDOW_LAYERS, staging_blobs_per_group};
use super::window_plan::{gdn_index, qsa_layer};
use super::window_record::{ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowOps, WindowPolicy, record_window};
use super::{
    Arg, Command, Context, Error, OriginalCapture, OriginalGraphResources, OriginalVerifier, OriginalVerifyGdnJournal,
    OriginalVerifyGdnStage, OriginalVerifyGeometry, OriginalVerifyGraphResources, OriginalVerifyResources, Result,
    combine_head, command, down, ffn, gdn_fused, handle, resources,
};
use crate::{OriginalNativeEmbedRows, OriginalNativeHeadGraphResources};

/// Producers with no genuine capturable owner in this tree: none. Every `WindowOps` call is bound; what is
/// unavailable at run time is reported by `unsealed_window_assets` and by the per-producer refusals above.
pub const UNBOUND_PRODUCERS: &[&str] = &[];

/// Per-layer routed-expert blob sizes (`expert_layout().blob_bytes(l)`): the
/// PCIe share staged by a copy kernel moves whole blobs. Retained for the
/// graphs' lifetime with the expert source that defines them.
#[derive(Clone, Debug)]
pub struct OriginalVerifyExpertLayout {
    blob_bytes: [usize; WINDOW_LAYERS],
    /// Gate, up and down bytes of one expert per layer (the three registered spans the PCIe copy kernel reads).
    role_bytes: Option<[[usize; 3]; WINDOW_LAYERS]>,
}

/// The all-owner aggregate of one captured window graph: the GDN journal, the
/// twelve QSA images and the head rows (`OriginalVerifyResources`), plus the
/// graph-referenced embedding rows and the expert blob layout, and the weight
/// bindings of every producer family. A graph cannot pair owners of different contexts.
pub struct OriginalVerifyWindowResources<'ctx> {
    base: OriginalVerifyResources<'ctx>,
    embed: OriginalNativeEmbedRows<'ctx>,
    experts: OriginalVerifyExpertLayout,
    rows: usize,
    /// Native MMVQ projection matrices of the 36 GDN and 12 QSA layers (attached by the model adapter).
    proj: Option<OriginalVerifyProjBinding<'ctx>>,
    /// hc weights of the 48 layers, the final mixer and the optional PLE block.
    gr: Option<OriginalVerifyGrBinding<'ctx>>,
    /// QSA norms and indexer projections of the 12 QSA layers.
    qsa: Option<OriginalVerifyQsaBinding<'ctx>>,
    /// Router, shared experts and routed expert formats of the 48 layers.
    moe: Option<OriginalVerifyMoeBinding<'ctx>>,
    /// The per-card fused-GR decisions, read once by `prepare`.
    gr_cfg: Option<GrConfig>,
}
macro_rules! unattached {
    ($producer:literal, $what:literal) => {
        Error::InvalidDriverValue(concat!(
            "Original verifier producer unbound: ",
            $producer,
            ": ",
            $what,
            " not attached"
        ))
    };
}

/// The recorder's producer set over one graph's capture stream and resources.
pub(crate) struct OriginalVerifyWindowOps<'c, 's, 'ctx> {
    capture: &'c mut OriginalCapture<'s, 'ctx>,
    resources: &'c mut OriginalVerifyWindowResources<'ctx>,
    t: usize,
    groups: usize,
    policy: WindowPolicy,
    /// The GDN kernel switches (`original_verify_window_gdn_fused.rs`).
    gdn: gdn_fused::GdnFusedPolicy,
    /// The combine and head-mix kernel switches (`original_verify_window_combine_head.rs`).
    combine_head: combine_head::CombineHeadKernels,
    /// D3 `WAIT_M_ROWS`: the ring of a wait on flag M deferred to the copy of the CPU rows (`wait_rows.rs`).
    wait_m_ring: Option<u32>,
}

#[cfg(test)]
#[path = "original_verify_window_ops/tests.rs"]
mod tests;

#[path = "original_verify_window_ops/all_window_assets.rs"]
mod all_window_assets;
#[allow(unused_imports)]
pub(super) use all_window_assets::all_window_assets;
#[allow(unused_imports)]
use all_window_assets::unsealed_keys;
#[allow(unused_imports)]
pub use all_window_assets::unsealed_window_assets;
#[path = "original_verify_window_ops/gdn_stages.rs"]
mod gdn_stages;
#[path = "original_verify_window_ops/hits_combine.rs"]
mod hits_combine;
#[path = "original_verify_window_ops/original_verifier.rs"]
mod original_verifier;
#[path = "original_verify_window_ops/window_launches.rs"]
mod window_launches;
#[path = "original_verify_window_ops/qsa_prelude_ops.rs"]
mod qsa_prelude_ops;
#[path = "original_verify_window_ops/side_qsa_branches.rs"]
mod side_qsa_branches;
#[path = "original_verify_window_ops/side_shared_expert.rs"]
mod side_shared_expert;
#[path = "original_verify_window_ops/window_ops_kernels_and_pcie_plan.rs"]
mod window_ops_kernels_and_pcie_plan;
#[path = "original_verify_window_ops/wait_rows.rs"]
mod wait_rows;
#[allow(unused_imports)]
pub(crate) use original_verifier::graph_oom_at;
