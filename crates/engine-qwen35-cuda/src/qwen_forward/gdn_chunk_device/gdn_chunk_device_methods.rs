//! Groups the submodules `chunk_device_batch_compute`, `chunk_device_construction`, `chunk_device_finish_cleanup`.
//! Split out of `chunk_device` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "gdn_chunk_device_methods/chunk_device_batch_compute.rs"]
mod chunk_device_batch_compute;
#[path = "gdn_chunk_device_methods/chunk_device_construction.rs"]
mod chunk_device_construction;
#[path = "gdn_chunk_device_methods/chunk_device_finish_cleanup.rs"]
mod chunk_device_finish_cleanup;
