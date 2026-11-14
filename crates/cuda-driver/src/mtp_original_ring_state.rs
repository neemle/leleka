//! Private Original qsa_state Cursor16 carve + selected MTP main-bank loans.
//! Addresses derive from whole owned banks; no DeviceBuffer-shaped fake views.
use super::{
    Cell, Context, DeviceBuffer, Error, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_PINNED_HOST_BYTES, MTP_ORIGINAL_WINDOW,
    MappedOwner, PAGE_BYTES, RESERVE, Rc, Result, checked, combine, zero_bytes,
};
use crate::ffi::BufferHandle;
#[derive(Clone)]
pub(super) struct StateLayout {
    pub(super) sizes: [usize; 12],
    pub(super) offsets: [usize; 12],
    pub(super) bytes: usize,
    pub(super) slots: usize,
    pub(super) resident: bool,
}
pub(super) struct Selected<'ctx> {
    context: &'ctx Context<'ctx>,
    pub(super) layout: StateLayout,
    state: Option<DeviceBuffer<'ctx>>,
    main: Rc<DeviceBuffer<'ctx>>,
    main_bytes: usize,
    main_spans: [(usize, usize); 7],
    pinned: [Option<MappedOwner>; 2],
    failed: bool,
    retained: Cell<bool>,
}

/// Not a numerical/canonical certificate. Owns actual state initialization resources
/// before the Original main Bump arena is allocated.
pub(super) struct PreparedState<'ctx> {
    context: &'ctx Context<'ctx>,
    layout: StateLayout,
    state: Option<DeviceBuffer<'ctx>>,
    pinned: [Option<MappedOwner>; 2],
    mapped: Option<MappedOwner>,
}

#[path = "mtp_original_ring_state/a16.rs"]
mod a16;
#[allow(unused_imports)]
use a16::a16;
#[path = "mtp_original_ring_state/cleanup_fns.rs"]
mod cleanup_fns;
#[path = "mtp_original_ring_state/pin_failure.rs"]
mod pin_failure;
#[path = "mtp_original_ring_state/selected.rs"]
mod selected;
#[allow(unused_imports)]
pub(super) use pin_failure::pin_failure;
