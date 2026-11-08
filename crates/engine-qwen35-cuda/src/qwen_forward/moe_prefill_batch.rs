//! Original Strata PREFILL MoE router + shared expert over a whole micro-window of genuine FFN reads (STRA-169,
//! option B). It is the batched replacement of the per-row `MoeRouteStage::route_from_ffn` projection + route and of
//! the per-row decode-arithmetic shared tail, for the prompt path only. It consumes the closed driver program
//! `MoePrefillBatch`: BF16 router GEMM over the whole window -> verbatim `route_kernel<16>` -> native dequant FP16
//! shared gate / up / down GEMMs with `swiglu_pair` -> BF16 shared scalar gate (-> optionally the verbatim
//! `moe_combine`). Decode, MTP and the already correct routed MMQ / expert-bank path are untouched.
//!
//! Authority: rows come only from the caller's genuine FFN `ResidualReady` reads (origin `GrRole::Ffn(layer)` is
//! re-checked here); this module mints no `RoutedExperts`. It returns validated raw top-10 rows; Root turns each into
//! the producer-owned `RoutedExperts` with the one-function hook of `route_batch_row` (see the delivery notes), which
//! reuses `route_with`'s own distinctness / range / ordering checks. Nothing is published unless the WHOLE window
//! drained finite: a refusal anywhere refuses every row.
#![allow(dead_code)]
use super::contract::{Dimension, Error, LayerId, Result, TokenLayer};
use super::gr::ResidualReady;
use super::qsa_index::driver_error;
use super::shared_expert_workspace::validate_descriptors;
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole, ModelBinding, MoeWeightDescriptor};
use leleka_cuda_driver::{
    Context, DeviceBuffer, GdnGemm, GdnNativeFormat, MOE_BATCH_MAX_TOKENS, MOE_BATCH_SCRATCH_BYTES, MoePrefillBatch,
    MoeRouteBatch,
};

/// The shared exclusively loaned GEMM adapter every batched step receives.
type GemmRef<'a> = &'a dyn GdnGemm;

const MIXED: usize = 2560;
const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const FF: usize = 640;
/// The unchanged independent working reserve every batched producer leaves free.
const RESERVE: usize = 128 * 1024 * 1024;

/// BF16 router / shared-scalar GEMM profile. `HighOnly` is the original default (`STRATA_PREFILL_BF16X2=0`);
/// `HighPlusLow` adds each activation's BF16 remainder as a second accumulating GEMM and is separately
/// profile-bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) enum MoeBf16Profile {
    HighOnly,
    HighPlusLow,
}

/// Persistent owner of everything a batched MoE step needs beyond per-call buffers: the closed driver program owner
/// (status words, combine row map, two pinned modules) and one FP16 dequantization scratch. The GEMM adapter is NOT
/// owned here: it is the shared, exclusively loaned workspace of the common native batch owner and is passed to every
/// step. Create and charge it once per context; Root stores it next to the other batched resources.
pub(in crate::qwen_forward) const MOE_PREFILL_PERSISTENT_BYTES: usize = 3_279_396;
pub(in crate::qwen_forward) struct MoePrefillResources<'ctx> {
    context: &'ctx Context<'ctx>,
    batch: Option<MoePrefillBatch<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    profile: MoeBf16Profile,
}

/// The exact whole shared-expert weight owners of one layer, in the order of
/// `shared_expert_workspace::validate_descriptors`: gate, up, down, scalar. `keys` are the actual binding
/// descriptors the cache resolved the buffers from; sizes and kinds are re-checked here.
pub(in crate::qwen_forward) struct SharedWeights<'a, 'ctx> {
    pub(in crate::qwen_forward) keys: &'a [MoeWeightDescriptor; 4],
    pub(in crate::qwen_forward) buffers: [&'a DeviceBuffer<'ctx>; 4],
}

/// One row of a clean window: the genuine FFN read's identity and its raw validated top-10.
pub(in crate::qwen_forward) struct RouteRow {
    /// The actual binding of the FFN read this row was routed from (a row cannot be relabelled to another binding).
    binding: BindingIdentity,
    /// The FFN role of the producer read, retained for the consumer's current-session origin fence.
    origin: GrRole,
    pub(in crate::qwen_forward) identity: TokenLayer,
    pub(in crate::qwen_forward) ids: [i32; SELECTED],
    pub(in crate::qwen_forward) weights: [f32; SELECTED],
    // Only this module can mint a row (from a clean drained window).
    _sealed: (),
}

/// The genuine FFN reads of the consecutive rows of one window of one layer, with the binding they must belong to.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct WindowReads<'a> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) reads: &'a [&'a ResidualReady],
}

/// Optional Original combine inputs: the exact `[10 * T][2560]` f32 routed-down matrix and the HOST row map (a
/// permutation of `0..10 * T`; checked by the driver, which also owns the device copy).
pub(in crate::qwen_forward) struct CombineInput<'a, 'ctx> {
    pub(in crate::qwen_forward) dm: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward) slot: &'a [i32],
}

/// Products of a clean window. `shared` / `sg` (and `bo` when the combine ran) are device owners handed to the
/// caller; they must be released with [`MoeMicroProducts::release`].
pub(in crate::qwen_forward) struct MoeMicroProducts<'ctx> {
    rows: Vec<RouteRow>,
    shared: Option<DeviceBuffer<'ctx>>,
    sg: Option<DeviceBuffer<'ctx>>,
    bo: Option<DeviceBuffer<'ctx>>,
    /// The scanned-finite `[T][10]` f32 route weights of the drained window, retained only when the combine was
    /// deferred (`combine == None`); consumed by [`MoePrefillStage::combine_micro`] as the combine's weights.
    route_weights: Option<DeviceBuffer<'ctx>>,
}

/// The window `combine_micro` completes: the binding and layer it belongs to and the identities of the rows it must
/// hold, in order.
pub(in crate::qwen_forward) struct CombineWindow<'a> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) expected: &'a [TokenLayer],
}

/// What the genuine caller lends a window: the actual device context, the persistent prefill resources and the
/// exclusively loaned shared GEMM workspace adapter.
pub(in crate::qwen_forward) struct PrefillLoans<'a, 'ctx> {
    pub(in crate::qwen_forward) current: &'ctx Context<'ctx>,
    pub(in crate::qwen_forward) resources: &'a mut MoePrefillResources<'ctx>,
    pub(in crate::qwen_forward) gemm: GemmRef<'a>,
}

/// Per-call device owners, released together unless handed to the caller.
struct Buffers<'ctx> {
    mixed: DeviceBuffer<'ctx>,
    mixed_h: DeviceBuffer<'ctx>,
    mixed_bf: DeviceBuffer<'ctx>,
    mixed_bf_lo: Option<DeviceBuffer<'ctx>>,
    logits: DeviceBuffer<'ctx>,
    ids: DeviceBuffer<'ctx>,
    weights: DeviceBuffer<'ctx>,
    sgate: DeviceBuffer<'ctx>,
    sup: DeviceBuffer<'ctx>,
    sh_h: DeviceBuffer<'ctx>,
    shared: DeviceBuffer<'ctx>,
    sg: DeviceBuffer<'ctx>,
    bo: Option<DeviceBuffer<'ctx>>,
}

pub(crate) struct MoePrefillStage;

#[cfg(test)]
mod tests;

#[path = "moe_prefill_batch/route_micro.rs"]
mod route_micro;
pub(in crate::qwen_forward) use route_micro::WindowOperands;
use route_micro::{
    CombineOperands, MicroInputs, assemble_products, check_combine_window, combine_on_device, route_on_device,
    validate_micro,
};
#[path = "moe_prefill_batch/impl_moeprefillresources.rs"]
mod impl_moeprefillresources;
#[allow(unused_imports)]
use impl_moeprefillresources::admit;
#[allow(unused_imports)]
use impl_moeprefillresources::down_format;
#[allow(unused_imports)]
use impl_moeprefillresources::f32_bytes;
#[allow(unused_imports)]
use impl_moeprefillresources::gate_up_format;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use impl_moeprefillresources::validate_route_row;
#[path = "moe_prefill_batch/device_bytes_fn.rs"]
mod device_bytes_fn;
#[allow(unused_imports)]
use device_bytes_fn::device_bytes;
#[allow(unused_imports)]
use device_bytes_fn::release_pool;
#[path = "moe_prefill_batch/impl_moeprefillstage.rs"]
mod impl_moeprefillstage;
