//! Moved out of the parent module by STRA-338: impl Arguments, impl Module, impl MappedOwner.

#[allow(unused_imports)]
use super::*;

impl Arguments {
    pub(crate) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.values.len() * std::mem::size_of::<Arg>()
            + self.pointers.capacity() * std::mem::size_of::<*mut c_void>()
    }
    pub(crate) fn new(values: Vec<Arg>) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(values.len())
            .map_err(|_| Error::HostAllocation)?;
        Ok(Self {
            values: values.into_boxed_slice(),
            pointers,
        })
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Module {
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        _: usize,
        _: [u32; 3],
        _: [u32; 3],
        _: u32,
        _: usize,
        _: &mut Arguments,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self, _: u64, _: u64, _: usize, _: usize) -> Result<()> {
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
impl MappedOwner {
    pub(crate) fn new() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn new_sized(_: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn new_for_state(_: &crate::Context<'_>, _: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn zero_state(&self, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn bytes(&self) -> usize {
        HOST_BYTES
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read_into(&self, _: usize, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
