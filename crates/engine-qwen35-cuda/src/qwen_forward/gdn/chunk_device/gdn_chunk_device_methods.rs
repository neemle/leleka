//! The `GdnChunkDevice` methods by phase: construction and admission, per-row and batch compute, finish and cleanup.

use super::{
    BindingIdentity, CHUNK_DEVICE_CHARGE, Cell, ChunkEdge, ChunkReadout, Context, DenseWeightCache, DeviceBuffer,
    Error, GdnChunkDevice, GdnChunkMicro, GdnChunkRow, GdnChunkSeal, GdnChunkStart, GdnPrior, GdnRowQueue,
    HISTORY_ELEMENTS, ModelBinding, Rc, ReadoutDownload, Result, STATE_ELEMENTS, VALUES, allocate, download,
    download_unchecked, driver_error, micro_rows, mirror_reuse_enabled, pool_enabled, preflight_budget, upload,
    validate_values,
};

mod chunk_device_batch_compute;
mod chunk_device_construction;
mod chunk_device_finish_cleanup;
