//! Private closed Original sampler module ABI. No caller raw pointers or dynamic symbol resolver.
use crate::original_sampler::SamplerParams;
use crate::{Error, Result, combine};
use std::ffi::CStr;
pub(crate) enum Arg {
    Address(u64),
    NullAddress,
    I32(i32),
    Params(SamplerParams),
}
/// Grid `[x, y]`, `block` threads and dynamic shared bytes of one sampler kernel launch.
#[derive(Clone, Copy)]
pub(crate) struct SamplerLaunchShape {
    pub(crate) grid: [u32; 2],
    pub(crate) block: u32,
    pub(crate) shared: u32,
}
pub(crate) struct Command {
    values: Vec<Arg>,
    null: u64,
    pointers: Vec<*mut std::ffi::c_void>,
    addresses: Vec<u64>,
}
impl Command {
    pub(crate) fn new(values: Vec<Arg>) -> Self {
        Self { values, null: 0, pointers: Vec::new(), addresses: Vec::new() }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod enabled {
    use super::*;
    use libc::{c_int, c_uint, c_void};
    type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type ModuleLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
    type ModuleFunction = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> c_int;
    type Launch = unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    struct Library(*mut c_void);
    impl Library {
        fn open(name: &'static CStr) -> Result<Self> {
            // SAFETY: fixed private library name and owned dlopen reference.
            let p = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if p.is_null() { Err(Error::LibraryUnavailable) } else { Ok(Self(p)) }
        }
    }
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: actual owned dlopen handle.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
    macro_rules! symbol {
        ($l:ident,$s:literal,$t:ty) => {{
            // SAFETY: exact fixed Linux CUDA symbol and signature.
            let p = unsafe { libc::dlsym($l.0, $s.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($s.to_str().expect("fixed ABI")));
            }
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    fn check(op: &'static str, c: c_int) -> Result<()> {
        if c == 0 { Ok(()) } else { Err(Error::Driver { operation: op, code: c }) }
    }
    fn check_launch_shape(grid: [u32; 2], block: u32, shared: u32) -> Result<()> {
        if grid[0] == 0 || grid[1] == 0 || !matches!(block, 32 | 128 | 256 | 1024) || shared > 32768 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Rebuilds the parameter pointer array of `args` (and the uint64 parameter slots it points to).
    fn bind_arguments(args: &mut Command) -> Result<()> {
        args.pointers.clear();
        args.pointers.try_reserve_exact(args.values.len()).map_err(|_| Error::HostAllocation)?;
        args.addresses.clear();
        args.addresses.try_reserve_exact(args.values.len()).map_err(|_| Error::HostAllocation)?;
        args.addresses.resize(args.values.len(), 0);
        for (index, arg) in args.values.iter_mut().enumerate() {
            args.pointers.push(match arg {
                Arg::Address(x) => {
                    // CUDA consumes an actual uint64_t parameter, never
                    // the unspecified Rust representation of BufferHandle.
                    args.addresses[index] = *x;
                    (&mut args.addresses[index] as *mut u64).cast()
                }
                Arg::NullAddress => (&mut args.null as *mut u64).cast(),
                Arg::I32(x) => (x as *mut i32).cast(),
                Arg::Params(x) => (x as *mut SamplerParams).cast(),
            });
        }
        Ok(())
    }
    pub(crate) struct KernelModule {
        _library: Option<Library>,
        module: Option<usize>,
        functions: Vec<usize>,
        launch: Launch,
        unload: Destroy,
    }
    impl KernelModule {
        pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
            if ptx.last() != Some(&0) || entries.is_empty() || entries.len() > 32 {
                return Err(Error::InvalidQwenShape);
            }
            let library = Library::open(c"libcuda.so.1")?;
            let load = symbol!(library, c"cuModuleLoadData", ModuleLoad);
            let function = symbol!(library, c"cuModuleGetFunction", ModuleFunction);
            let mut owner = Self {
                launch: symbol!(library, c"cuLaunchKernel", Launch),
                unload: symbol!(library, c"cuModuleUnload", Destroy),
                _library: Some(library),
                module: None,
                functions: Vec::new(),
            };
            owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
            if let Err(e) = owner.load_functions(load, function, ptx, entries) {
                return combine(Err(e), owner.close());
            }
            Ok(owner)
        }
        fn load_functions(
            &mut self,
            load: ModuleLoad,
            function: ModuleFunction,
            ptx: &'static [u8],
            entries: &'static [&'static CStr],
        ) -> Result<()> {
            let mut m = std::ptr::null_mut(); // SAFETY: actual immutable pinned NUL PTX.
            check("cuModuleLoadData", unsafe { load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
            if m.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleLoadData"));
            }
            self.module = Some(m as usize);
            for entry in entries {
                let mut f = std::ptr::null_mut(); // SAFETY: real module, static declared symbol.
                check("cuModuleGetFunction", unsafe { function(&mut f, m, entry.as_ptr()) })?;
                if f.is_null() {
                    return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
                }
                self.functions.push(f as usize);
            }
            Ok(())
        }
        pub(crate) fn launch(&self, index: usize, shape: SamplerLaunchShape, args: &mut Command) -> Result<()> {
            let SamplerLaunchShape { grid, block, shared } = shape;
            check_launch_shape(grid, block, shared)?;
            let function = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
            bind_arguments(args)?;
            // SAFETY: owned boxed command fields and exact producer-declared
            // ABI persist until drain; Driver copies the parameter pointer array
            // during this call. No pointer/entry escapes to public callers.
            check("cuLaunchKernel", unsafe {
                (self.launch)(
                    function as *mut c_void,
                    grid[0],
                    grid[1],
                    1,
                    block,
                    1,
                    1,
                    shared,
                    std::ptr::null_mut(),
                    args.pointers.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn close(mut self) -> Result<()> {
            self.close_inner()
        }
        fn close_inner(&mut self) -> Result<()> {
            if let Some(m) = self.module.take() {
                // SAFETY: actual module after real queue drain.
                let result = check("cuModuleUnload", unsafe { (self.unload)(m as *mut c_void) });
                if result.is_err()
                    && let Some(library) = self._library.take()
                {
                    std::mem::forget(library);
                }
                result
            } else {
                Ok(())
            }
        }
    }
    impl Drop for KernelModule {
        fn drop(&mut self) {
            let _ = self.close_inner();
        }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use enabled::KernelModule;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct KernelModule;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl KernelModule {
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: SamplerLaunchShape, args: &mut Command) -> Result<()> {
        let _ = (&args.values, &args.null, &args.pointers, &args.addresses);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
