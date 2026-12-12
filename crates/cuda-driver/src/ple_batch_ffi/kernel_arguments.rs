//! Argument pack for PLE batch kernel launches, plus the stub Blas and KernelModule used on builds without a 64-bit
//! Linux/Windows CUDA driver: every operation there answers Error::UnsupportedPlatform.

use super::{BatchArg, KernelArguments};

impl KernelArguments {
    pub(crate) fn new(values: Vec<BatchArg>) -> Self {
        Self { values: values.into_boxed_slice(), null: 0, pointers: Vec::new(), addresses: Vec::new() }
    }
    /// The integer arguments in order (addresses and floats left out): what a plan test compares a width against.
    #[cfg(test)]
    pub(crate) fn integers(&self) -> Vec<i64> {
        self.values
            .iter()
            .filter_map(|value| match value {
                BatchArg::I32(x) => Some(i64::from(*x)),
                BatchArg::I64(x) => Some(*x),
                BatchArg::U32(x) => Some(i64::from(*x)),
                _ => None,
            })
            .collect()
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Blas {
    pub(crate) fn load(_: BufferHandle, _: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream(&self) -> usize {
        0
    }
    pub(crate) fn gemm_bf16(&self, _: GemmOperands, _: GemmDims, _: GemmScalars<'_>) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn gemm_f16(&self, _: GemmOperands, _: GemmDims, _: GemmScalars<'_>) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn gemm_bf16_interleaved_ab(&self, _: GemmOperands, _: i32, _: bool, _: GemmScalars<'_>) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn gemm_gdn(&self, _: GemmOperands, _: GemmDims, _: GdnGemmLayout, _: &f32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl KernelModule {
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: LinearLaunch, args: &mut KernelArguments) -> Result<()> {
        let _ = (&args.values, &args.null, &args.pointers, &args.addresses);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_cluster(&self, _: usize, _: ClusterShape, _: usize, _: &mut KernelArguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_dynamic(&self, _: usize, _: LinearLaunch, _: u32, _: &mut KernelArguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn device_geometry(&self) -> Result<DeviceGeometry> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
