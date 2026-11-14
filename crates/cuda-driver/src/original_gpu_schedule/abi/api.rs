//! Api stand-in for platforms without the CUDA driver (feature off, or not 64-bit Linux/Windows): every
//! call returns UnsupportedPlatform, so the GPU schedule compiles everywhere and fails cleanly at load.

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn load() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_create(&self, _: bool) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_sync(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_query(&self, _: usize) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_priority(&self, _: usize) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_wait(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_create(&self, _: bool) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_record(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_query(&self, _: usize) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_sync(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn elapsed(&self, _: usize, _: usize) -> Result<f32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn begin(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn end(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn nodes(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn instantiate(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn graph_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn exec_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn upload(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_h2d(&self, _: u64, _: &[u8], _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn raise_u32_after(&self, _: usize, _: usize, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_h2d_many(&self, _: &[(u64, &[u8])], _: usize, _: bool) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write_u32_after(&self, _: usize, _: u64, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn can_write_u32(&self) -> bool {
        false
    }
    pub(crate) fn raise_flag_after(&self, _: usize, _: usize, _: u64, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
