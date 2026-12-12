//! Private fixed-symbol ABI for literal Original MTP ring/tail assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::mtp_dense_kv::original_int8::abi::LaunchShape;
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
    Words3([u64; 3]),
    GrMulti(Box<[u64; 114]>),
    Params(crate::SamplerParams),
}
pub(crate) struct Arguments {
    values: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Arguments {
    pub(crate) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.values.len() * std::mem::size_of::<Arg>()
            + self.pointers.capacity() * std::mem::size_of::<*mut c_void>()
            + self.values.iter().map(|a| if matches!(a, Arg::GrMulti(_)) { 114 * 8 } else { 0 }).sum::<usize>()
    }

    /// The three words of a check launch (buffer, count, status word), when the arguments are exactly those.
    pub(crate) fn check_words(&self) -> Option<(u64, i32, u64)> {
        match &*self.values {
            [Arg::U64(data), Arg::I32(count), Arg::U64(flag)] => Some((*data, *count, *flag)),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn gr_words(&self) -> Option<&[u64; 114]> {
        match &*self.values {
            [Arg::GrMulti(words)] => Some(words),
            _ => None,
        }
    }

    pub(crate) fn new(values: Vec<Arg>) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(values.len()).map_err(|_| Error::HostAllocation)?;
        Ok(Self { values: values.into_boxed_slice(), pointers })
    }
}
#[repr(C)]
pub(crate) struct Copy2D {
    src_x: usize,
    src_y: usize,
    src_type: u32,
    src_host: *const c_void,
    src_dev: u64,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x: usize,
    dst_y: usize,
    dst_type: u32,
    dst_host: *mut c_void,
    dst_dev: u64,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width: usize,
    height: usize,
}
// Must stay bit-identical to CUDA_MEMCPY2D (LP64): the driver reads it through a raw pointer in `copy2d`.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<Copy2D>() == 128 && std::mem::align_of::<Copy2D>() == 8);
    assert!(std::mem::offset_of!(Copy2D, src_type) == 16 && std::mem::offset_of!(Copy2D, src_host) == 24);
    assert!(std::mem::offset_of!(Copy2D, src_dev) == 32 && std::mem::offset_of!(Copy2D, src_pitch) == 48);
    assert!(std::mem::offset_of!(Copy2D, dst_type) == 72 && std::mem::offset_of!(Copy2D, dst_host) == 80);
    assert!(std::mem::offset_of!(Copy2D, dst_dev) == 88 && std::mem::offset_of!(Copy2D, dst_pitch) == 104);
    assert!(std::mem::offset_of!(Copy2D, width) == 112 && std::mem::offset_of!(Copy2D, height) == 120);
};
impl Copy2D {
    /// The copy that splits the queries from the gate of every head: rows of `2 * head_dim` floats to rows of
    /// `head_dim`, one per head.
    pub(crate) fn q_split(src: u64, dst: u64, shape: &leleka_cuda_model::DraftShape) -> Self {
        let row = shape.head_dim * 4;
        Self {
            src_x: 0,
            src_y: 0,
            src_type: 2,
            src_host: std::ptr::null(),
            src_dev: src,
            src_array: std::ptr::null_mut(),
            src_pitch: 2 * row,
            dst_x: 0,
            dst_y: 0,
            dst_type: 2,
            dst_host: std::ptr::null_mut(),
            dst_dev: dst,
            dst_array: std::ptr::null_mut(),
            dst_pitch: row,
            width: row,
            height: shape.heads,
        }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod driver_backed;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use driver_backed::Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Module {
    pub(crate) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    pub(crate) fn configure_gr(&self, _n: usize) -> Result<(usize, usize)> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: LaunchShape, _: usize, _: &mut Arguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self, _: u64, _: u64, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_sync(&self, _: u64, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn fence_legacy_stream(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn zero(&self, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy2d(&self, _: &Copy2D, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_host(&self, _dst: u64, _source: &[u8], _stream: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
#[cfg(test)]
#[path = "../../../../../mtp_original_full_ffi/tests.rs"]
mod tests;
