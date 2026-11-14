//! Test helpers of the GR GPU proofs: the xorshift step of Rng, f32 byte encoding, buffer upload/download wrappers,
//! and run_all, which launches kernels in order on the workspace stream and drains it.

use super::{BufferHandle, Context, DeviceBuffer, KernelArguments, Launch, NativeBatchWorkspace, Rng};
use crate::ple_batch_ffi::LinearLaunch;

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

pub(super) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    out
}
pub(super) fn upload<'c>(context: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut b = context.allocate(bytes.len().max(16)).expect("alloc");
    let mut padded = bytes.to_vec();
    padded.resize(b.len(), 0);
    b.copy_from(&padded).expect("upload");
    b
}
pub(super) fn h(b: &DeviceBuffer<'_>) -> BufferHandle {
    b.handle.expect("handle")
}
pub(super) fn download(b: &DeviceBuffer<'_>) -> Vec<u8> {
    b.copy_to_owned(b.len()).expect("download")
}

/// Runs the launches in order on the workspace stream and drains.
pub(super) fn run_all(context: &Context<'_>, workspace: &NativeBatchWorkspace<'_>, launches: Vec<Launch<'_>>) {
    let blas = workspace.blas().expect("blas");
    let guard = context.enter().expect("enter");
    let mut keep = Vec::new();
    for (module, index, grid, block, args) in launches {
        let mut args = KernelArguments::new(args);
        module.launch(index, LinearLaunch::new(grid as u32, block, blas.stream()), &mut args).expect("launch");
        keep.push(args);
    }
    blas.synchronize().expect("sync");
    guard.finish().expect("finish");
    drop(keep);
}
