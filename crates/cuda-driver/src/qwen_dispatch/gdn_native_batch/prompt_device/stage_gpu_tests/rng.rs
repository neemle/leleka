//! Helpers of the stage GPU proofs: a deterministic xorshift generator (finite f32/f16 values), buffer upload/download
//! helpers, and Old, which launches the existing GDN kernels on a stream as the reference side.

use super::{A, Context, DeviceBuffer, GdnStream, Kernel, KernelArguments, KernelModule, Old, Rng, ffi};
use crate::ple_batch_ffi::LinearLaunch;

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(super) fn f(&mut self, scale: f32) -> f32 {
        ((self.next() % 20001) as f32 / 10000.0 - 1.0) * scale
    }
    /// A finite f16 bit pattern.
    pub(super) fn f16(&mut self) -> u16 {
        let r = self.next();
        (((r >> 3) & 1) as u16) << 15 | ((1 + (r >> 8) % 30) as u16) << 10 | ((r >> 20) & 0x3ff) as u16
    }
}
pub(super) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    out
}
pub(super) fn upload<'c>(context: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut b = context.allocate(bytes.len().max(16).next_multiple_of(16)).expect("alloc");
    let mut padded = bytes.to_vec();
    padded.resize(b.len(), 0);
    b.copy_from(&padded).expect("upload");
    b
}
pub(super) fn hd(b: &DeviceBuffer<'_>) -> ffi::BufferHandle {
    b.handle.expect("handle")
}
pub(super) fn download(b: &DeviceBuffer<'_>, n: usize) -> Vec<u8> {
    b.copy_to_owned(b.len()).expect("download")[..n].to_vec()
}
pub(super) fn words(b: &DeviceBuffer<'_>, n: usize) -> Vec<u32> {
    download(b, n * 4).chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
/// One kernel launch of the reference side: the kernel, its grid and block, and its arguments.
pub(super) type OldLaunch = (Kernel, [u32; 3], [u32; 3], Vec<ffi::KernelArg>);

impl Old<'_> {
    pub(super) fn run(&self, launches: Vec<OldLaunch>) {
        let guard = self.context.enter().expect("enter");
        for (kernel, grid, block, args) in launches {
            let mut args = ffi::GdnPrefillArguments::new(&args).expect("args");
            self.context
                .driver
                .api
                .launch_gdn_native(
                    self.funcs.get(kernel),
                    GdnStream::from_raw(self.stream),
                    crate::GdnGeometry { grid, block },
                    &mut args,
                )
                .expect("launch");
        }
        self.context.driver.api.synchronize().expect("sync");
        guard.finish().expect("finish");
    }
}
pub(super) fn run_stage(
    context: &Context<'_>,
    stream: usize,
    module: &KernelModule,
    launches: Vec<(usize, u32, Vec<A>)>,
) {
    let guard = context.enter().expect("enter");
    let mut keep = Vec::new();
    for (index, grid, args) in launches {
        let mut args = KernelArguments::new(args);
        module.launch(index, LinearLaunch::new(grid, 256, stream), &mut args).expect("launch");
        keep.push(args);
    }
    context.driver.api.synchronize().expect("sync");
    guard.finish().expect("finish");
    drop(keep);
}
