//! ONE loaded actual-row transport proof. No source admission, ModelBinding,
//! session advancement, standalone Load or full-model qualification is minted.
use super::*;
use crate::qwen_forward::gr::DetachedGrRead;
use crate::qwen_forward::session::{QwenStepTxn, ResetReplaySnapshot, chunk::ChunkAttentionRow};
use crate::qwen_forward::{
    contract::{Dimension, TokenId},
    dense_weight_cache::DenseWeightCache,
    executor::QwenForward,
    gdn::GdnStage,
    input::InputStage,
    kar_ple_cache::KarPleCache,
    moe_route::MoeRouteStage,
    session::QwenSession,
};
use std::cell::{Cell, RefCell};
thread_local! {
    static OLD: Cell<bool> = const { Cell::new(false) };
    static COPIED: Cell<bool> = const { Cell::new(false) };
    static CANCELLED_ON_COPY: Cell<bool> = const { Cell::new(false) };
    static PACKETS: RefCell<Option<Vec<Box<[f32]>>>> = const { RefCell::new(None) };
}
struct Observation;
pub(crate) struct DirectDownReport {
    differences: usize,
    words: usize,
    cancelled_after_copy: bool,
    allocated_unchanged: bool,
    reset_exact: bool,
    guards: bool,
}
type ObservedArm = (Vec<ExpertReady>, Vec<Box<[f32]>>);
const SLOTS: [usize; 3] = [9, 0, 4];
/// Genuine selected rows supply scope/origin; both packet sets and the source stay owned for the final close.
struct Probe<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    scope: &'a DownScope<'ctx>,
    payload: &'a [f32],
    source: TransportBuffer<'ctx>,
    old_parts: Vec<TransportBuffer<'ctx>>,
    direct_parts: Vec<TransportBuffer<'ctx>>,
}
/// What the first two arms and the cancelled arm established; the reference outputs and packets stay for recovery.
struct DirectRun {
    reference: Vec<ExpertReady>,
    old_packets: Vec<Box<[f32]>>,
    original_unchanged: bool,
    allocated: usize,
    differences: usize,
    words: usize,
}
/// The loaded direct-Down inputs of one fresh session; every arm is run against the same snapshot.
pub(crate) struct LoadedArms<'a, 'k, 'ctx> {
    pub(crate) binding: &'a ModelBinding,
    pub(crate) context: &'a Rc<Context<'ctx>>,
    pub(crate) session: &'a mut QwenSession<'ctx>,
    pub(crate) kar: &'a mut KarPleCache<'k>,
    pub(crate) cache: &'a mut MoeWeightCache<'ctx>,
    pub(crate) dense: &'a DenseWeightCache<'ctx>,
}

#[path = "moe_group_down_direct_gpu/policy.rs"]
mod policy;
#[allow(unused_imports)]
use policy::arm_attention_reads;
#[allow(unused_imports)]
use policy::arm_chunk_rows;
#[allow(unused_imports)]
use policy::arm_consume_inputs;
#[allow(unused_imports)]
use policy::arm_ffn_rows;
#[allow(unused_imports)]
use policy::arm_prepare_row;
#[allow(unused_imports)]
use policy::arm_tokens;
#[allow(unused_imports)]
use policy::cancel_probe;
#[allow(unused_imports)]
use policy::compare;
#[allow(unused_imports)]
pub(super) use policy::copy_completed;
#[allow(unused_imports)]
pub(super) use policy::observe_packet;
#[allow(unused_imports)]
pub(super) use policy::policy;
#[path = "moe_group_down_direct_gpu/arm.rs"]
mod arm;
#[allow(unused_imports)]
use arm::arm;
#[allow(unused_imports)]
use arm::corrupted_bytes;
#[allow(unused_imports)]
use arm::preflight_copy;
#[allow(unused_imports)]
use arm::probe_payload;
#[allow(unused_imports)]
use arm::refuse_alien_scope;
#[path = "moe_group_down_direct_gpu/probe.rs"]
mod probe;
#[allow(unused_imports)]
use probe::output_differences;
#[allow(unused_imports)]
use probe::same_outputs;
#[allow(unused_imports)]
use probe::transport_probe;
#[path = "moe_group_down_direct_gpu/loaded_arms.rs"]
mod loaded_arms;
