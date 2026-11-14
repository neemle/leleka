//! Groups the submodules `chain_construction_and_buffers`, `chain_projection_convolution`, `chain_readout_and_finish...
//! Split out of `chain` to keep its files under the line limit.

use super::{
    BindingIdentity, CHANNELS, Cell, Chain, Context, DeviceBuffer, DeviceOperand, DeviceProduct, Error, GdnLayerInput,
    GdnMatrixKind, GdnMatrixLayout, GdnRowQueue, HISTORY_ELEMENTS, Product, QkReturn, QkScratch, QkvInput, QueueInputs,
    QueuedRow, Rc, ReadoutClaim, RecurrenceBorrow, RefCell, Result, Role, ScalarRecurrenceBorrow, TokenLayer, VALUES,
    allocate, dispatch_projection, download, driver_error, normalize_retained_qk, validate_values,
};

mod chain_construction_and_buffers;
mod chain_projection_convolution;
mod chain_readout_and_finish;
mod chain_row_queue;
