//! Moved out of the parent module by STRA-338: impl KernelArguments, impl Blas, impl KernelModule.

#[allow(unused_imports)]
use super::*;

impl KernelArguments {
    pub(crate) fn new(values: Vec<BatchArg>) -> Self {
        Self { values: values.into_boxed_slice(), null: 0, pointers: Vec::new(), addresses: Vec::new() }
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: i32,
        _: i32,
        _: &f32,
        _: &f32,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_f16(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: i32,
        _: i32,
        _: &f32,
        _: &f32,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16_interleaved_ab(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: bool,
        _: &f32,
        _: &f32,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_gdn(
        &self,
        _: bool,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: usize,
        _: &f32,
    ) -> Result<()> {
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
    pub(crate) fn launch(&self, _: usize, _: u32, _: u32, _: usize, args: &mut KernelArguments) -> Result<()> {
        let _ = (&args.values, &args.null, &args.pointers, &args.addresses);
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_cluster(
        &self,
        _: usize,
        _: [u32; 2],
        _: u32,
        _: u32,
        _: u32,
        _: usize,
        _: &mut KernelArguments,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
