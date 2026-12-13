//! Private closed on-stream ABI for Original prompt grouping. Registered as a
//! child of ffi: only admitted real MMQ modules/arguments can reach these calls.
use super::{
    BufferHandle, FunctionHandle, MmqArguments, MmqFixupArguments, MmqIq1MGateUpArguments, MmqOriginalGatherArguments,
    MmqOriginalSwigluArguments, MmqQuantArguments, MmqResidentArguments,
};
use crate::mmq::Layout;
use crate::{Error, Result};
/// The most 16-byte words one gather copies: the three matrices of one expert. The largest is a Q8_0 expert of
/// Qwen4-35B (3 x 1,114,112 bytes), served from expert weight files; the copy kernel takes any length.
pub(crate) const GATHER_MAX_WORDS: u32 = 208_896;
/// Each variant retains the same fixed owned ABI as the old synchronous entry.
/// No public caller can supply an arbitrary function, raw parameter list or grid.
pub(crate) enum Command {
    Gather(FunctionHandle, u32, MmqOriginalGatherArguments),
    Helper(FunctionHandle, u32, MmqResidentArguments),
    Swiglu(FunctionHandle, u32, MmqOriginalSwigluArguments),
    Quantize(FunctionHandle, Layout, MmqQuantArguments),
    Project(FunctionHandle, Layout, u32, MmqArguments),
    Fixup(FunctionHandle, u32, MmqFixupArguments),
    /// The IQ1_M Gate/Up of the staged experts: grid is (row tiles, column tiles, experts).
    Iq1MGateUp(FunctionHandle, (u32, u32, u32), MmqIq1MGateUpArguments),
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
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
        if n == 0 { Ok(()) } else { Err(Error::Driver { operation: name, code: n }) }
    }
    impl Api {
        pub(crate) fn load() -> Result<Self> {
            // SAFETY: fixed NUL-terminated library name and flags.
            let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
            if library.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            fn symbol(l: &Library, n: &'static CStr) -> Result<Handle> {
                // SAFETY: live dlopen handle and a NUL-terminated static symbol name.
                let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
                if p.is_null() {
                    Err(Error::MissingSymbol(n.to_str().unwrap_or("Original ring symbol")))
                } else {
                    Ok(p)
                }
            }
            // SAFETY: non-null `cuLaunchKernel` address; `Launch` is its exact Linux64 C signature.
            let launch = unsafe { std::mem::transmute::<Handle, Launch>(symbol(&library, c"cuLaunchKernel")?) };
            // SAFETY: non-null `cuMemcpyHtoDAsync_v2` address; `H2D` is its exact Linux64 C signature.
            let copy = unsafe { std::mem::transmute::<Handle, H2D>(symbol(&library, c"cuMemcpyHtoDAsync_v2")?) };
            Ok(Self { _library: library, launch, copy })
        }
        /// Sources are the actual registered immutable bank slices, retained by
        /// the ring owner until used/drain. Destination is a real arena slot.
        pub(crate) fn copy_registered(&self, destination: BufferHandle, source: &[u8], stream: usize) -> Result<()> {
            if stream == 0 || source.is_empty() {
                return Err(Error::InvalidProjectionShape);
            }
            destination.validate_projection_extent(source.len(), 16)?;
            // SAFETY: destination extent validated (16-byte aligned) and `source` is a registered immutable bank slice
            // the ring keeps retained (`Ring.bank` Rc) until `Ring::drain`/close synchronized this non-default
            // `stream`.
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.copy)(destination.0, source.as_ptr().cast(), source.len(), stream as Handle)
            })
        }
        pub(crate) fn enqueue(&self, command: &mut Command, stream: usize) -> Result<()> {
            if stream == 0 {
                return Err(Error::InvalidProjectionShape);
            }
            let g = geometry(command)?;
            // Same literal launch geometries/owned ABI as ffi.rs old methods;
            // only the genuine private scheduling stream replaces null/default.
            // SAFETY: `f` is an admitted module function; `parameters` points into the heap-boxed argument
            // struct of `command`, which the ring/transport keeps (`commands` Vec, capacity reserved up
            // front) until its stream drained; the driver copies the parameter values at launch.
            check("cuLaunchKernel", unsafe {
                (self.launch)(
                    g.function.0 as Handle,
                    g.grid.0,
                    g.grid.1,
                    g.grid.2,
                    g.block.0,
                    g.block.1,
                    1,
                    g.shared,
                    stream as Handle,
                    g.parameters,
                    std::ptr::null_mut(),
                )
            })
        }
    }
    /// A launch over the staged experts (at most 16 a group) with row and column tiles.
    fn iq1m_grid_admitted(grid: (u32, u32, u32)) -> bool {
        grid.0 != 0 && grid.1 != 0 && (1..=16).contains(&grid.2)
    }
    /// The grid, block and dynamic shared bytes of an admitted command, and its owned parameter list.
    struct Geometry {
        function: FunctionHandle,
        grid: (u32, u32, u32),
        block: (u32, u32),
        shared: u32,
        parameters: *mut *mut c_void,
    }
    fn geometry(command: &mut Command) -> Result<Geometry> {
        let (function, grid, block, shared, admitted, parameters) = match command {
            Command::Gather(f, words, a) => {
                (*f, (words.div_ceil(256), 1, 1), (256, 1), 0, (1..=GATHER_MAX_WORDS).contains(words), a.parameters())
            }
            Command::Helper(f, words, a) => {
                (*f, (words.div_ceil(256), 1, 1), (256, 1), 0, (1..=209715200).contains(words), a.parameters())
            }
            Command::Swiglu(f, rows, a) => {
                let grid = (MmqOriginalSwigluArguments::grid_x(*rows), 1, 1);
                (*f, grid, (256, 1), 0, (1..=81920).contains(rows), a.parameters())
            }
            Command::Quantize(f, l, a) => {
                let admitted = l.tokens != 0 && l.tokens <= 81920 && l.padded_columns.is_multiple_of(512);
                (*f, (l.tokens, l.padded_columns / 512, 1), (128, 1), 0, admitted, a.parameters())
            }
            Command::Project(f, l, grid, a) => (*f, (*grid, 1, 1), (32, 8), l.shared, *grid != 0, a.parameters()),
            Command::Fixup(f, grid, a) => (*f, (*grid, 4, 1), (32, 4), 0, *grid != 0, a.parameters()),
            Command::Iq1MGateUp(f, grid, a) => (*f, *grid, (256, 1), 0, iq1m_grid_admitted(*grid), a.parameters()),
        };
        if !admitted {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(Geometry { function, grid, block, shared, parameters })
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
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
