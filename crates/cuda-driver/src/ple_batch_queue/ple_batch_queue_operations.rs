//! The files that implement the operations of one type, one responsibility each: compose phases, bring-up, close,
//! compose.
//! One impl split over these files so that each stays under the line limit.

use super::{
    A, Blas, BufferHandle, Command, Context, DeviceBuffer, ENTRIES, Error, KernelModule, NativeBatchWorkspace,
    PACK_ENTRIES, PLE_BATCH_QUEUE_BYTES, PleBatchCompletion, PleBatchQueue, PleBatchSources, PleBf16Mode,
    PleClosedWeights, RESERVE, Result, SIZES, ScanExtent, assets, combine, float_staging, push, scan, staging,
};

mod compose_phases;
mod ple_batch_queue_bring_up;
mod ple_batch_queue_close;
mod ple_batch_queue_compose;
