//! Private fixed-symbol ABI for the literal INT8 prompt and append assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::{Context, Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
}
/// Grid, block size and dynamic shared memory of one kernel launch: the launch extent the kernel runs with.
#[derive(Clone, Copy)]
pub(crate) struct LaunchGeometry {
    pub(crate) grid: [u32; 3],
    pub(crate) block: u32,
    pub(crate) shared_bytes: u32,
}
impl LaunchGeometry {
    /// The launch extent `grid` blocks of `block` threads with `shared_bytes` of dynamic shared memory.
    #[inline]
    pub(crate) const fn new(grid: [u32; 3], block: u32, shared_bytes: u32) -> Self {
        Self { grid, block, shared_bytes }
    }
}
pub(crate) struct Arguments {
    values: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Arguments {
    pub(crate) fn new(values: Vec<Arg>) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(values.len()).map_err(|_| Error::HostAllocation)?;
        Ok(Self { values: values.into_boxed_slice(), pointers })
    }
}
/// Enters the context, loads `ptx` there and pops; a failed pop poisons the context and forgets the module.
pub(crate) fn load_in_context(
    c: &Context<'_>,
    ptx: &'static [u8],
    entries: &'static [&'static CStr],
) -> Result<Module> {
    let g = c.enter()?;
    let load = Module::load(ptx, entries);
    let pop = g.finish();
    match load {
        Ok(m) => {
            if let Err(e) = pop {
                c.poisoned.set(true);
                std::mem::forget(m);
                return Err(e);
            }
            Ok(m)
        }
        Err(e) => combine(Err(e), pop),
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod enabled {
    use super::*;
    type Load = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
    type Function = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> i32;
    type Unload = unsafe extern "C" fn(*mut c_void) -> i32;
    type Device = unsafe extern "C" fn(*mut i32) -> i32;
    type Attr = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
    type FuncAttr = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;
    type Launch = unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }
    fn check(op: &'static str, code: i32) -> Result<()> {
        if code == 0 { Ok(()) } else { Err(Error::Driver { operation: op, code }) }
    }
    macro_rules! sym {
        ($l:ident,$n:literal,$t:ty) => {{
            let p = unsafe { libc::dlsym($l.0, $n.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($n.to_str().expect("static ABI")));
            }
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    pub(crate) struct Module {
        library: Option<Library>,
        module: Option<usize>,
        functions: Vec<usize>,
        launch: Launch,
        unload: Unload,
        func_attr: FuncAttr,
        caps: [u32; 3],
    }
    impl Module {
        pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
            if ptx.windows(8).any(|w| w == b"UNSEALED") || ptx.last() != Some(&0) {
                return Err(Error::UnsupportedQwenOperation);
            }
            let l = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
            if l.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let load = sym!(l, c"cuModuleLoadData", Load);
            let get = sym!(l, c"cuModuleGetFunction", Function);
            let dev = sym!(l, c"cuCtxGetDevice", Device);
            let attr = sym!(l, c"cuDeviceGetAttribute", Attr);
            let caps = device_caps(dev, attr)?;
            let mut owner = Self {
                launch: sym!(l, c"cuLaunchKernel", Launch),
                unload: sym!(l, c"cuModuleUnload", Unload),
                func_attr: sym!(l, c"cuFuncSetAttribute", FuncAttr),
                caps,
                library: Some(l),
                module: None,
                functions: Vec::new(),
            };
            owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
            let result = owner.init_functions((load, get), ptx, entries);
            if let Err(e) = result {
                return combine(Err(e), owner.close());
            }
            Ok(owner)
        }
        /// Loads the module image and resolves every entry; the module and functions stay recorded for `close`.
        fn init_functions(
            &mut self,
            (load, get): (Load, Function),
            ptx: &'static [u8],
            entries: &'static [&'static CStr],
        ) -> Result<()> {
            let mut m = std::ptr::null_mut();
            check("cuModuleLoadData", unsafe { load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
            if m.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleLoadData"));
            }
            self.module = Some(m as usize);
            for n in entries {
                let mut f = std::ptr::null_mut();
                check("cuModuleGetFunction", unsafe { get(&mut f, m, n.as_ptr()) })?;
                if f.is_null() {
                    return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
                }
                self.functions.push(f as usize);
            }
            Ok(())
        }
        /// (compute-capability major, minor, max dynamic shared memory per block with the opt-in).
        pub(crate) fn caps(&self) -> [u32; 3] {
            self.caps
        }
        pub(crate) fn launch(
            &self,
            index: usize,
            geometry: LaunchGeometry,
            stream: usize,
            args: &mut Arguments,
        ) -> Result<()> {
            let LaunchGeometry { grid, block, shared_bytes: shared } = geometry;
            if grid.contains(&0)
                || !matches!(block, 64 | 128 | 256 | 1024)
                || !matches!(shared, 0 | 45584 | 37904 | 46096 | 54288)
                || stream == 0
            {
                return Err(Error::InvalidQwenShape);
            }
            let f = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
            if shared > 48 * 1024 {
                // The Original's cudaFuncSetAttribute(MaxDynamicSharedMemorySize) before a >48 KiB launch
                // (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8).
                check("cuFuncSetAttribute", unsafe { (self.func_attr)(f as *mut c_void, 8, shared as i32) })?;
            }
            args.pack();
            let (f, stream, pointers) = (f as *mut c_void, stream as *mut c_void, args.pointers.as_mut_ptr());
            check("cuLaunchKernel", unsafe {
                (self.launch)(f, grid[0], grid[1], grid[2], block, 1, 1, shared, stream, pointers, std::ptr::null_mut())
            })
        }
        pub(crate) fn close(mut self) -> Result<()> {
            self.close_inner()
        }
        fn close_inner(&mut self) -> Result<()> {
            if let Some(m) = self.module.take() {
                let r = check("cuModuleUnload", unsafe { (self.unload)(m as *mut c_void) });
                if r.is_err()
                    && let Some(l) = self.library.take()
                {
                    std::mem::forget(l);
                }
                r
            } else {
                Ok(())
            }
        }
    }
    /// The current Context's compute capability `[major, minor, opt-in shared]`; it must be sm_80+ with 45584 B of
    /// shared.
    fn device_caps(dev: Device, attr: Attr) -> Result<[u32; 3]> {
        let mut device = 0;
        check("cuCtxGetDevice", unsafe { dev(&mut device) })?;
        let mut major = 0;
        let mut minor = 0;
        let mut shared = 0;
        let mut optin = 0;
        check("cuDeviceGetAttribute", unsafe { attr(&mut major, 75, device) })?;
        check("cuDeviceGetAttribute", unsafe { attr(&mut minor, 76, device) })?;
        check("cuDeviceGetAttribute", unsafe { attr(&mut shared, 8, device) })?;
        // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (the Original's smpbo for the opt-in).
        check("cuDeviceGetAttribute", unsafe { attr(&mut optin, 97, device) })?;
        if major < 8 || shared < 45584 {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok([major.max(0) as u32, minor.max(0) as u32, optin.max(0) as u32])
    }
    impl Arguments {
        /// Points `pointers` at every value in order.
        fn pack(&mut self) {
            self.pointers.clear();
            for v in &mut self.values {
                self.pointers.push(match v {
                    Arg::U64(x) => (x as *mut u64).cast(),
                    Arg::I32(x) => (x as *mut i32).cast(),
                    Arg::I64(x) => (x as *mut i64).cast(),
                    Arg::F32(x) => (x as *mut f32).cast(),
                });
            }
        }
    }
    impl Drop for Module {
        fn drop(&mut self) {
            let _ = self.close_inner();
        }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use enabled::Module;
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
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn caps(&self) -> [u32; 3] {
        [0; 3]
    }
    pub(crate) fn launch(&self, _: usize, _: LaunchGeometry, _: usize, _: &mut Arguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
