//! The step-local `Chain` of GDN stage products, split by phase: construction and buffers, scalar projection and
//! convolution stages, readout and finish, and the one-drain row queue. All phases share the chain's private slots.

use super::{
    BindingIdentity, Cell, Chain, Context, DeviceBuffer, DeviceOperand, DeviceProduct, Error, GdnLayerInput,
    GdnMatrixKind, GdnMatrixLayout, GdnRowQueue, Product, QkReturn, QkScratch, QkvInput, QueueInputs, QueuedRow, Rc,
    ReadoutClaim, RecurrenceBorrow, RefCell, Result, Role, ScalarRecurrenceBorrow, TokenLayer, allocate,
    dispatch_projection, download, driver_error, normalize_retained_qk, validate_values, GdnShape,
};

mod chain_projection_convolution;
mod chain_row_queue;
mod chain_slots;
mod readout_drain;
