//! Live Original index image. Only actual checkpoint copies and accepted-key
//! replay create prefix authority; a final image cannot be relabelled earlier.
use super::resident_transfer::Transfer;
use super::*;
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};
const CHECKPOINT_BYTES: usize = 1536 + 512 + 512 + 4;
struct Origin;
struct Coverage {
    end: Cell<usize>,
}
struct Saved<'ctx> {
    origin: Rc<Origin>,
    epoch: u64,
    coverage: Rc<Coverage>,
    end: usize,
    bytes: DeviceBuffer<'ctx>,
    pool: Weak<RefCell<Vec<DeviceBuffer<'ctx>>>>,
}
/// Checkpoint buffers a live index keeps for reuse: a superseded checkpoint returns its 2564 bytes here instead of
/// `cuMemFree` (which waits for the device), and the next one takes them instead of `cuMemGetInfo` + `cuMemAlloc`.
const POOLED: usize = 64;
#[derive(Clone)]
pub struct OriginalQsaIndexCheckpoint<'ctx>(Rc<Saved<'ctx>>);
pub struct OriginalQsaResidentIndex<'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    epoch: u64,
    coverage: Rc<Coverage>,
    pub(super) end: usize,
    image: [Option<DeviceBuffer<'ctx>>; 4],
    copy: Option<Transfer>,
    failed: bool,
    pub(super) in_flight: bool,
    pub(super) unpublished: bool,
    pool: Rc<RefCell<Vec<DeviceBuffer<'ctx>>>>,
}
/// What one resident chunk continues from: the live index and the checkpoint it must stand at.
pub struct ResidentContinuation<'index, 'prior, 'ctx> {
    pub resident: &'index mut OriginalQsaResidentIndex<'ctx>,
    pub prior: &'prior OriginalQsaIndexCheckpoint<'ctx>,
}
/// Actual pending index batch. Forgetting it leaves owner in-flight/refusing new
/// use; dropping without an explicit replay likewise refuses publication.
pub struct OriginalQsaIndexBatch<'index, 'weights, 'ctx> {
    pub(super) owner: &'index mut OriginalQsaResidentIndex<'ctx>,
    pub(super) start: OriginalQsaIndexCheckpoint<'ctx>,
    pub(super) raw: Option<DeviceBuffer<'ctx>>,
    pub(super) gamma: &'weights DeviceBuffer<'ctx>,
    pub(super) rows: usize,
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "qsa_verification_commit.rs"]
pub(crate) mod verification_commit;

#[path = "qsa_resident_index/image_bytes_fn.rs"]
mod image_bytes_fn;
#[allow(unused_imports)]
use image_bytes_fn::image_bytes;
#[path = "qsa_resident_index/impl_originalqsaindexbatch.rs"]
mod impl_originalqsaindexbatch;
#[path = "qsa_resident_index/impl_originalqsaresidentindex.rs"]
mod impl_originalqsaresidentindex;
#[path = "qsa_resident_index/impl_originalqsaresidentindex_2.rs"]
mod impl_originalqsaresidentindex_2;
