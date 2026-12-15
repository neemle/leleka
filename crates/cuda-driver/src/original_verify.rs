//! Original Verifier physical arena, retained GDN operands and accepted-prefix
//! commit. Numerical owners only: the runtime must bind genuine current session
//! lineage before each window and publication. No prompt-GEMM fallback.
#[allow(unsafe_code)]
pub(crate) mod abi;
pub(crate) mod chain;
pub(crate) mod combine_head;
#[allow(unsafe_code)]
mod diag;
pub(crate) mod down;
pub(crate) mod draft;
pub(crate) mod ffn;
pub(crate) mod finite_verdict;
pub(crate) mod gdn_fused;
pub(crate) mod gr;
pub(crate) mod kernels;
mod layer_counts;
mod layout;
mod logits;
#[allow(unsafe_code)]
mod mapped;
pub(crate) mod moe;
pub(crate) mod planner;
mod profile;
pub(crate) mod proj;
pub(crate) mod qsa;
pub(crate) mod sm120;
#[cfg(test)]
mod window_gpu;
pub(crate) mod window_plan;
pub(crate) mod window_record;
use crate::original_gpu_schedule::{OriginalCapture, OriginalGraphResources, resources};
use crate::{Context, DeviceBuffer, DeviceRef, Error, Result, combine};
use abi::{Arg, Command, Module};
pub use diag::{
    OriginalVerifyDiag, original_verify_diagnostics, original_verify_live_count, original_verify_release_live,
    write_original_verify_diagnostics,
};
pub use layout::{OriginalVerifyExtent, OriginalVerifyGeometry, OriginalVerifyLayout, OriginalVerifySpan};
pub use logits::{
    LogitRows, LogprobReadout, RowLogprob, analyse_row, logpos_topk_from_environment, top_k, write_row_line,
    write_window_logprobs,
};
use mapped::{MappedAllocation, MappedRouteOperands, RouteRowSpan};
pub use profile::{OriginalVerifyProfile, PROFILE_STAMPS_PER_LAYER, profile_stamp_slot, profile_stamp_words};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
const ASSET: &[u8] = concat!(include_str!("original_verify.ptx"), "\0").as_bytes();
const QSA_ASSET: &[u8] = concat!(include_str!("original_verify_qsa.ptx"), "\0").as_bytes();
const ASSET_SHA: [u8; 32] = [
    208, 218, 218, 103, 21, 251, 128, 139, 179, 40, 130, 145, 253, 74, 92, 41, 231, 143, 215, 250, 110, 112, 242, 185,
    77, 34, 15, 134, 11, 180, 51, 83,
];
const QSA_ASSET_SHA: [u8; 32] = [
    245, 123, 65, 130, 226, 25, 43, 231, 245, 211, 25, 231, 165, 224, 47, 170, 95, 194, 69, 192, 97, 66, 108, 210, 191,
    193, 57, 207, 69, 58, 220, 5,
];
const QSA_ENTRIES: &[&str] = &["verify_qsa_append_analytic", "verify_qsa_append_table"];
const RESERVE: usize = 128 << 20;
const EPS: f32 = 1e-6;
mod gdn_shape;
pub use gdn_shape::OriginalGdnShape;
const ENTRIES: &[&str] = &[
    "verify_gdn_conv_l2_multi_kernel",
    "verify_gdn_conv_commit_kernel",
    "verify_gdn_ab_multi_kernel",
    "verify_gdn_step_norm_multi_kernel",
    "verify_embedding_gather_dev_kernel",
    "verify_broadcast_streams_kernel",
    "verify_copy_indexed_kernel",
    "verify_fetch_blobs_kernel",
    "verify_rebase_ptrs_kernel",
    "verify_add_streams_broadcast_kernel",
    "verify_ident_hits_kernel",
    "verify_gather_rows_16",
    "verify_gather_rows_4",
    "verify_gather_rows_1",
    "verify_map_ids_kernel",
    "verify_row_top_prob_kernel",
    "verify_mtp_select_kernel",
    "verify_dense_steps_kernel",
    "verify_window_ids_kernel",
    "verify_wait_flag_ge_kernel",
    "verify_resident_plan_kernel",
    "verify_wait_flag_ge_or_kernel",
    "verify_copy_i32_unless_kernel",
    "verify_copy_or_zero_kernel",
    "verify_gpu_stamp_kernel",
    "verify_copy_from_mapped_kernel",
    "verify_copy_rows_from_mapped_kernel",
    "verify_doorbell_publish_kernel",
    "verify_copy_i32_from_mapped_kernel",
    "verify_clear_status",
    "verify_scan_logits",
];

/// Real contiguous Original canonical state/history allocation. Constructor
/// takes the ACTUAL prompt-end F32 bytes; no implicit zero/new-session relabel.
/// Runtime authenticates those bytes against its GdnPrior before calling.
struct Canonical<'ctx> {
    context: &'ctx Context<'ctx>,
    shape: OriginalGdnShape,
    buffer: Option<DeviceBuffer<'ctx>>,
    failed: Cell<bool>,
}
pub struct OriginalVerifyCanonicalGdn<'ctx> {
    inner: Rc<Canonical<'ctx>>,
}

/// The sealed window modules loaded so far: the asset name, the module and the kernel names it provides.
pub(crate) type WindowModules = Vec<(&'static str, Rc<Module>, Vec<&'static str>)>;
struct Physical<'ctx> {
    context: &'ctx Context<'ctx>,
    layout: OriginalVerifyLayout,
    arena: Option<DeviceBuffer<'ctx>>,
    prof: Option<DeviceBuffer<'ctx>>,
    mapped: [RefCell<Option<MappedAllocation>>; 15],
    module: Option<Module>,
    qsa_module: Option<Module>,
    window: RefCell<WindowModules>,
    generation: Cell<u64>,
    failed: Cell<bool>,
}
/// One genuine fixed max-T bank. Root keeps this in every captured graph's
/// resource aggregate; commands retain the stable ABI through final graph drain.
pub struct OriginalVerifyBank<'ctx> {
    physical: Rc<Physical<'ctx>>,
    /// The window staged last (`stage`, `stage_commit`); empty after `rearm`.
    staged: StagedWindow,
    generation: u64,
    released: bool,
    /// Registered expert banks a window's PCIe DMA reads (`publish_gpu_plan`), held until the copy-stream fence.
    pcie_sources: Vec<Rc<crate::MappedExpertBank<'ctx>>>,
    /// `Verifier::set_pcie_mode` of the recorded window graphs (0 DMA, 2 copy kernel): how `publish_gpu_plan` stages,
    /// and with the copy kernel the per-layer gate/up/down lengths the graphs copy (every published span must match).
    pub(crate) pcie_mode: u8,
    pub(crate) pcie_roles: Option<Vec<[usize; 3]>>,
    /// `WindowPolicy::resident_only` of the recorded window graphs: they read no PCIe or CPU leg, so every plan must
    /// send every entry to a VRAM group and a group without a published plan is refused.
    pub(crate) resident_only: bool,
}
/// Actual final residual row from a COMPLETED all-T verification graph. This
/// retains the true arena; old generation refuses before every driver consumer.
/// It carries no session/target provenance: Root binds the genuine txn separately.
pub struct OriginalVerifyRow<'ctx> {
    physical: Rc<Physical<'ctx>>,
    generation: u64,
    position: usize,
}
/// Actual whole residual/token bank from a successful completed window.
/// Retains the real allocation, not a mapped-host alias or runtime capability.
/// Consumers validate again before capture/replay; next staging invalidates it.
pub struct OriginalVerifyWindow<'ctx> {
    physical: Rc<Physical<'ctx>>,
    generation: u64,
    rows: usize,
    position: usize,
    sampled_ids: [i32; 8],
}
/// All actual GDN non-matrix source operands. Matrix projections are Root's
/// genuine native MMVQ producer, ordered before the retained operand consumers.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum OriginalVerifyGdnStage {
    Conv = 0,
    AlphaBeta = 1,
    Recurrence = 2,
}
pub struct OriginalVerifyGdnWeights<'ctx> {
    pub conv: DeviceRef<'ctx>,
    pub alpha: DeviceRef<'ctx>,
    pub beta: DeviceRef<'ctx>,
    pub dt: DeviceRef<'ctx>,
    pub a: DeviceRef<'ctx>,
    pub norm: DeviceRef<'ctx>,
}
pub struct OriginalVerifyGdnJournal<'ctx> {
    physical: Rc<Physical<'ctx>>,
    canonical: Rc<Canonical<'ctx>>,
    weights: Vec<OriginalVerifyGdnWeights<'ctx>>,
    ple: Option<DeviceRef<'ctx>>,
    commands: RefCell<Vec<Command>>,
}

/// Only real driver graph aggregates can implement this sealed association.
/// Root's all-layer aggregate returns its retained journal; runtime cannot mint it.
pub trait OriginalVerifyGraphResources<'ctx>: OriginalGraphResources {
    fn verifier_qsa(&self) -> &crate::OriginalVerifyQsaJournal<'ctx>;
    fn verifier_journal(&self) -> &OriginalVerifyGdnJournal<'ctx>;
}

/// The concrete all-owner resource aggregate for one captured verification
/// graph.  It retains the GDN state journal, the twelve QSA index images, and
/// the exact native-head output rows as one affine owner.  A graph cannot pair
/// a journal from one context with a head or QSA checkpoint from another.
pub struct OriginalVerifyResources<'ctx> {
    context: &'ctx Context<'ctx>,
    journal: OriginalVerifyGdnJournal<'ctx>,
    qsa: Rc<crate::OriginalVerifyQsaJournal<'ctx>>,
    head: crate::OriginalNativeHeadRows<'ctx>,
}
mod gpu_plan;
mod schedule;
pub(crate) use gpu_plan::dma_options_from_host;
pub use gpu_plan::{MAX_PCIE_FETCHES, OriginalVerifyGpuPlan, OriginalVerifyPcieSource};
#[cfg(any(test, feature = "expert-tier-probe"))]
mod expert_probe;
#[cfg(feature = "expert-tier-probe")]
pub use expert_probe::{OriginalExpertTierProbe, expert_probe_geometry};
pub use schedule::{
    OriginalVerifier, OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyWindowResult,
    OriginalVerifyWindowTokens,
};
mod original_verify_rearm;
pub use original_verify_rearm::OriginalVerifyRearm;
use original_verify_rearm::StagedWindow;
mod window_ops;
pub use gr::{
    HcHalfBuffers, HcLayerBuffers, HcOutputBuffers, OriginalHcShape, OriginalVerifyGrBinding, PleBuffers, PleKeyBuffer,
};
pub use moe::{OriginalVerifyExpertFormats, OriginalVerifyMoeBinding, OriginalVerifyMoeLayerWeights};
pub use proj::{
    OriginalVerifyGdnProjections, OriginalVerifyNativeMatrix, OriginalVerifyProjBinding, OriginalVerifyQsaProjections,
};
pub use qsa::{
    OriginalVerifyQsaBinding, OriginalVerifyQsaKvBinding, OriginalVerifyQsaLayerWeights, OriginalVerifyQsaPolicy,
    QsaRope,
};
pub use window_ops::{
    OriginalVerifyExpertLayout, OriginalVerifyWindowResources, UNBOUND_PRODUCERS, unsealed_window_assets,
};
pub use window_plan::{PlanLayout, WINDOW_LAYERS};
pub use window_record::{ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowOps, WindowPolicy, record_window};

mod share_window_modules;
use share_window_modules::admit;
use share_window_modules::check_canonical_lengths;
use share_window_modules::check_commands;
use share_window_modules::command;
pub(crate) use share_window_modules::gather_rows_module;
use share_window_modules::handle;
use share_window_modules::poison;
use share_window_modules::sealed_asset;
use share_window_modules::transport;
use share_window_modules::zero;
mod original_verify_gdn_journal;
pub(crate) use original_verify_gdn_journal::verify_assets_sealed;
