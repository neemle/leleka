//! Immutable dense draft K/V and complete bounded draft checkpoints.
use super::{
    BindingIdentity, Cell, Dimension, Error, ModelBinding, MtpFrame, Position, Rc, Result, TargetStepOrigin, TokenId,
    reserve,
};
use std::rc::Weak;
const WINDOW: usize = 32768;
const HALF_ROW: usize = 1024;
type HalfWindow = (Box<[u8]>, Box<[u8]>);
#[path = "mtp_state_chunk.rs"]
mod chunk;
#[path = "mtp_state_warming.rs"]
mod warming;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use chunk::MtpChunkNumericSnapshot;
pub(in crate::qwen_forward) use chunk::MtpChunkStage;
pub(in crate::qwen_forward) use warming::{ChunkModel, MtpKvPrefill, ReadyMtpKvPrefill};
struct CellPair {
    key: Box<[u8]>,
    value: Box<[u8]>,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct DenseKv {
    binding: BindingIdentity,
    owner: Rc<Cell<u64>>,
    next_position: u64,
    cells: Rc<Vec<Rc<CellPair>>>,
    produced: Option<MtpFrame>,
    // Only the immediate immutable parent; never retains a historical chain.
    parent: Weak<Vec<Rc<CellPair>>>,
}
pub(in crate::qwen_forward) struct MtpSession {
    binding: BindingIdentity,
    epoch: Rc<Cell<u64>>,
    next_position: u64,
    kv: DenseKv,
    residual: Option<Rc<Box<[f32]>>>,
    target_owner: Option<TargetStepOrigin>,
    retained: Rc<Cell<usize>>,
}
/// Test-only complete active immutable draft payload, never a restore capability.
/// Semantic ownership is checked before capture, not compared as raw Rc addresses.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) struct PrefixDraftSnapshot {
    binding: BindingIdentity,
    next_position: u64,
    last_frame_position: u64,
    last_frame_token: u32,
    last_frame_depth: u8,
    keys: Box<[u8]>,
    values: Box<[u8]>,
    residual: Box<[u32]>,
}

pub(in crate::qwen_forward) struct MtpCheckpoint {
    binding: BindingIdentity,
    epoch: Rc<Cell<u64>>,
    generation: u64,
    next_position: u64,
    kv: DenseKv,
    residual: Option<Rc<Box<[f32]>>>,
    target_owner: Option<TargetStepOrigin>,
    retained: Rc<Cell<usize>>,
}

/// The draft checkpoint taken after the first draft step, kept with the frame it was taken at so a window can
/// restore it instead of warming the draft again.
pub(in crate::qwen_forward) struct RetainedFirstSeed {
    pub(in crate::qwen_forward) checkpoint: MtpCheckpoint,
    pub(in crate::qwen_forward) frame: MtpFrame,
}

#[cfg(test)]
#[path = "mtp_state/tests.rs"]
mod tests;

#[path = "mtp_state/impl_densekv.rs"]
mod impl_densekv;
#[allow(unused_imports)]
use impl_densekv::validate_half;
#[path = "mtp_state/impl_mtpsession.rs"]
mod impl_mtpsession;
#[path = "mtp_state/impl_prefixdraftsnapshot.rs"]
mod impl_prefixdraftsnapshot;
#[allow(unused_imports)]
use impl_prefixdraftsnapshot::first_seed_retained_charge;
