//! The `GdnChunkDevice` methods by phase: construction and admission, per-row and batch compute, finish and cleanup.

use super::{
    BindingIdentity, Cell, ChunkEdge, ChunkReadout, Context, DenseWeightCache, DeviceBuffer, Error, GdnChunkDevice,
    GdnChunkMicro, GdnChunkRow, GdnChunkSeal, GdnChunkStart, GdnPrior, GdnRowQueue, GdnShape, ModelBinding, Rc,
    ReadoutDownload, Result, allocate, download, download_unchecked, driver_error, micro_rows, pool_enabled,
    preflight_budget, upload, validate_values,
};

mod chunk_device_batch_compute;
mod chunk_device_construction;
mod chunk_device_finish_cleanup;
