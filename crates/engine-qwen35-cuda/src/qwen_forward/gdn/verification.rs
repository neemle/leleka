//! Private actual device owners for bounded MTP verification, never canonical state.
use super::super::session::{
    TargetStepOrigin,
    chunk::{GdnChunkRow, GdnChunkStart},
};
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, GdnPrior, LayerId, Result, Stage, TokenLayer, allocate, chain,
    download, driver_error, validate_values, GdnShape,
};
#[cfg(test)]
use super::{CandidatePair, upload};
use leleka_cuda_driver::GdnStateFiniteGuard;
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

/// Verified rows kept per GDN layer.
const ROWS_PER_LAYER: usize = 3;
/// Device bytes of the verification workspace: three states, the four products of every slot, one readout, one status.
pub(in crate::qwen_forward) const fn device_bytes(shape: GdnShape) -> usize {
    3 * shape.state_bytes() + slots(shape) * shape.four_borrow_bytes() + shape.values * 4 + 4
}
/// Slots of the workspace: the verified rows of every GDN layer.
const fn slots(shape: GdnShape) -> usize {
    (shape.layers - shape.layers / shape.interval) * ROWS_PER_LAYER
}
/// Elements of the four products of a slot: the whole QK, H, gate and beta.
const fn counts(shape: GdnShape) -> [usize; 4] {
    [shape.channels, shape.channels, shape.heads, shape.heads]
}
const RESERVE: usize = 128 * 1024 * 1024;
type LayerStorage<'ctx> = ([DeviceBuffer<'ctx>; 3], GdnStateFiniteGuard<'ctx>);

pub(in crate::qwen_forward) struct ActiveLease {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    chunk: Rc<()>,
    generation: u64,
    count: usize,
    valid: Cell<bool>,
}
pub(in crate::qwen_forward) struct VerifiedRow {
    lease: Rc<ActiveLease>,
    start: GdnChunkStart,
    row: GdnChunkRow,
    history: Rc<Box<[f32]>>,
}

pub(in crate::qwen_forward) struct Workspace<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    operands: Vec<[Option<DeviceBuffer<'ctx>>; 4]>,
    states: [Option<DeviceBuffer<'ctx>>; 3],
    readout: Option<DeviceBuffer<'ctx>>,
    guard: Option<GdnStateFiniteGuard<'ctx>>,
    ready: Vec<Option<Weak<VerifiedRow>>>,
    active: Weak<ActiveLease>,
    generation: u64,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_fused: Option<(u64, Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>)>,
}

/// The device buffers one verified row's recurrence step touches: the prior state and the four producer products it
/// reads, the candidate state and the readout it writes.
pub(in crate::qwen_forward) struct VerifiedRowBuffers<'a, 'ctx> {
    pub(in crate::qwen_forward) state: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward) products: [&'a DeviceBuffer<'ctx>; 4],
    pub(in crate::qwen_forward) next: &'a mut DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward) readout: &'a mut DeviceBuffer<'ctx>,
}

pub(super) struct ReplaySeal {
    lease: Rc<ActiveLease>,
    last: Rc<VerifiedRow>,
    count: usize,
}

pub(super) struct PoolRow<'ctx> {
    owner: Rc<RefCell<Workspace<'ctx>>>,
    lease: Rc<ActiveLease>,
    index: usize,
    buffers: [Option<DeviceBuffer<'ctx>>; 4],
}

// Numerical transport proof only. This helper owns real CUDA buffers and calls
// the same production recurrence; it does not mint Binding/Row/Prefix authority.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod numeric_gpu;

mod compute_row;
pub(super) use compute_row::compute_row;
mod workspace;
