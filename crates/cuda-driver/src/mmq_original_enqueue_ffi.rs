//! Private closed on-stream ABI for Original prompt grouping. Registered as a
//! child of ffi: only admitted real MMQ modules/arguments can reach these calls.
use super::{
    BufferHandle, FunctionHandle, MmqArguments, MmqFixupArguments, MmqOriginalGatherArguments,
    MmqOriginalSwigluArguments, MmqQuantArguments, MmqResidentArguments,
};
use crate::mmq::Layout;
use crate::{Error, Result};
/// Each variant retains the same fixed owned ABI as the old synchronous entry.
/// No public caller can supply an arbitrary function, raw parameter list or grid.
pub(crate) enum Command {
    Gather(FunctionHandle, u32, MmqOriginalGatherArguments),
    Helper(FunctionHandle, u32, MmqResidentArguments),
    Swiglu(FunctionHandle, u32, MmqOriginalSwigluArguments),
    Quantize(FunctionHandle, Layout, MmqQuantArguments),
    Project(FunctionHandle, Layout, u32, MmqArguments),
    Fixup(FunctionHandle, u32, MmqFixupArguments),
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod platform {
    use super::*;
    use std::ffi::{CStr, c_void};
    type Handle = *mut c_void;
    type Launch = unsafe extern "C" fn(
        Handle,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    type H2D = unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> i32;
    struct Library(Handle);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is the single non-null dlopen reference `load` took; closed once with the table.
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }
    pub(crate) struct Api {
        _library: Library,
        launch: Launch,
        copy: H2D,
    }
    fn check(name: &'static str, n: i32) -> Result<()> {
        if n == 0 {
            Ok(())
        } else {
            Err(Error::Driver {
                operation: name,
                code: n,
            })
        }
    }
    impl Api {
        pub(crate) fn load() -> Result<Self> {
            // SAFETY: fixed NUL-terminated library name and flags.
            let library = Library(unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            });
            if library.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            fn symbol(l: &Library, n: &'static CStr) -> Result<Handle> {
                // SAFETY: live dlopen handle and a NUL-terminated static symbol name.
                let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
                if p.is_null() {
                    Err(Error::MissingSymbol(
                        n.to_str().unwrap_or("Original ring symbol"),
                    ))
                } else {
                    Ok(p)
                }
            }
            // SAFETY: non-null `cuLaunchKernel` address; `Launch` is its exact Linux64 C signature.
            let launch = unsafe {
                std::mem::transmute::<Handle, Launch>(symbol(&library, c"cuLaunchKernel")?)
            };
            // SAFETY: non-null `cuMemcpyHtoDAsync_v2` address; `H2D` is its exact Linux64 C signature.
            let copy = unsafe {
                std::mem::transmute::<Handle, H2D>(symbol(&library, c"cuMemcpyHtoDAsync_v2")?)
            };
            Ok(Self {
                _library: library,
                launch,
                copy,
            })
        }
        /// Sources are the actual registered immutable bank slices, retained by
        /// the ring owner until used/drain. Destination is a real arena slot.
        pub(crate) fn copy_registered(
            &self,
            destination: BufferHandle,
            source: &[u8],
            stream: usize,
        ) -> Result<()> {
            if stream == 0 || source.is_empty() {
                return Err(Error::InvalidProjectionShape);
            }
            destination.validate_projection_extent(source.len(), 16)?;
            // SAFETY: destination extent validated (16-byte aligned) and `source` is a registered immutable bank slice the ring keeps retained
            // (`Ring.bank` Rc) until `Ring::drain`/close synchronized this non-default `stream`.
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.copy)(
                    destination.0,
                    source.as_ptr().cast(),
                    source.len(),
                    stream as Handle,
                )
            })
        }
        pub(crate) fn enqueue(&self, command: &mut Command, stream: usize) -> Result<()> {
            if stream == 0 {
                return Err(Error::InvalidProjectionShape);
            }
            let (f, gx, gy, bx, by, shared, parameters) = match command {
                Command::Gather(f, words, a) => {
                    if *words == 0 || *words > 172800 {
                        return Err(Error::InvalidProjectionShape);
                    }
                    (*f, words.div_ceil(256), 1, 256, 1, 0, a.parameters())
                }
                Command::Helper(f, words, a) => {
                    if *words == 0 || *words > 209715200 {
                        return Err(Error::InvalidProjectionShape);
                    }
                    (*f, words.div_ceil(256), 1, 256, 1, 0, a.parameters())
                }
                Command::Swiglu(f, rows, a) => {
                    if !(1..=81920).contains(rows) {
                        return Err(Error::InvalidProjectionShape);
                    }
                    (
                        *f,
                        (*rows * 640).div_ceil(256),
                        1,
                        256,
                        1,
                        0,
                        a.parameters(),
                    )
                }
                Command::Quantize(f, l, a) => {
                    if l.tokens == 0 || l.tokens > 81920 || !l.padded_columns.is_multiple_of(512) {
                        return Err(Error::InvalidProjectionShape);
                    }
                    (
                        *f,
                        l.tokens,
                        l.padded_columns / 512,
                        128,
                        1,
                        0,
                        a.parameters(),
                    )
                }
                Command::Project(f, l, grid, a) => {
                    if *grid == 0 {
                        return Err(Error::InvalidProjectionShape);
                    }
                    (*f, *grid, 1, 32, 8, l.shared, a.parameters())
                }
                Command::Fixup(f, grid, a) => {
                    if *grid == 0 {
                        return Err(Error::InvalidProjectionShape);
                    }
                    (*f, *grid, 4, 32, 4, 0, a.parameters())
                }
            };
            // Same literal launch geometries/owned ABI as ffi.rs old methods;
            // only the genuine private scheduling stream replaces null/default.
            // SAFETY: `f` is an admitted module function; `parameters` points into the heap-boxed argument struct of `command`, which the ring/transport
            // keeps (`commands` Vec, capacity reserved up front) until its stream drained; the driver copies the parameter values at launch.
            check("cuLaunchKernel", unsafe {
                (self.launch)(
                    f.0 as Handle,
                    gx,
                    gy,
                    1,
                    bx,
                    by,
                    1,
                    shared,
                    stream as Handle,
                    parameters,
                    std::ptr::null_mut(),
                )
            })
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use platform::Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn load() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_registered(&self, _: BufferHandle, _: &[u8], _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn enqueue(&self, _: &mut Command, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
