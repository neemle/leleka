//! Private fixed-symbol ABI for literal Original MTP ring/tail assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
    U3([u32; 3]),
    Words3([u64; 3]),
    Words8([u64; 8]),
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
impl Arguments {
    /// Rebuilds the pointer table over the boxed, never-resized argument storage.
    #[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
    fn fill_pointers(&mut self) {
        self.pointers.clear();
        for v in &mut self.values {
            self.pointers.push(match v {
                Arg::U64(x) => (x as *mut u64).cast(),
                Arg::I32(x) => (x as *mut i32).cast(),
                Arg::I64(x) => (x as *mut i64).cast(),
                Arg::F32(x) => (x as *mut f32).cast(),
                Arg::U3(x) => x.as_mut_ptr().cast(),
                Arg::Words3(x) => x.as_mut_ptr().cast(),
                Arg::Words8(x) => x.as_mut_ptr().cast(),
            });
        }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod enabled {
    use super::*;
    type Load = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
    type Function = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> i32;
    type FunctionAttr = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;
    type Unload = unsafe extern "C" fn(*mut c_void) -> i32;
    type Copy = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32;
    type Device = unsafe extern "C" fn(*mut i32) -> i32;
    type Attr = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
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
                // SAFETY: self.0 is the non-null handle returned by this type's own dlopen; it is closed exactly once,
                // here.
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
            // SAFETY: the handle is a live dlopen handle and the symbol name is a NUL-terminated literal; null is
            // rejected right below.
            let p = unsafe { libc::dlsym($l.0, $n.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($n.to_str().expect("static ABI")));
            }
            // SAFETY: p is the non-null address of the named libcuda export and the target type is that export's C
            // signature (a plain pointer-sized fn pointer on 64-bit Linux, the only target this module is compiled
            // for).
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    /// Launch geometry as the caller supplied it; `validate` admits only the fixed shapes of the sealed kernels.
    #[derive(Clone, Copy)]
    struct Geometry {
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        stream: usize,
    }
    impl Geometry {
        fn validate(&self) -> Result<()> {
            if self.grid.contains(&0) || !block_ok(self.block) || !shared_ok(self.shared) || self.stream == 0 {
                return Err(Error::InvalidQwenShape);
            }
            Ok(())
        }
    }
    fn block_ok(block: [u32; 3]) -> bool {
        matches!(block, [64, 1, 1] | [128, 1, 1] | [256, 1, 1] | [1024, 1, 1] | [32, 4, 1] | [32, 8, 1] | [32, 1, 1])
    }
    fn shared_ok(shared: u32) -> bool {
        shared == 0
            || [8usize, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128]
                .into_iter()
                .any(|j| shared as usize == 128 * 76 * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024)
    }
    /// The device geometry checks of `Module::load`, run before any module is loaded.
    fn probe_device(dev: Device, attr: Attr) -> Result<()> {
        let mut device = 0;
        // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
        // `Context::enter` (module load / geometry probes are never called without it).
        check("cuCtxGetDevice", unsafe { dev(&mut device) })?;
        let mut major = 0;
        let mut shared = 0;
        // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
        // `Context::enter` (module load / geometry probes are never called without it).
        check("cuDeviceGetAttribute", unsafe { attr(&mut major, 75, device) })?;
        // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
        // `Context::enter` (module load / geometry probes are never called without it).
        check("cuDeviceGetAttribute", unsafe { attr(&mut shared, 8, device) })?;
        if !crate::arch_ptx::cc_major_ok(major) || shared < 45584 {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }
    pub(crate) struct Module {
        library: Option<Library>,
        module: Option<usize>,
        functions: Vec<usize>,
        launch: Launch,
        unload: Unload,
        copy: Copy,
        attr: FunctionAttr,
    }
    impl Module {
        pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
            if ptx.windows(8).any(|w| w == b"UNSEALED") || ptx.last() != Some(&0) {
                return Err(Error::UnsupportedQwenOperation);
            }
            // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop)
            // and null-checked next.
            let l = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
            if l.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let load = sym!(l, c"cuModuleLoadData", Load);
            let get = sym!(l, c"cuModuleGetFunction", Function);
            let dev = sym!(l, c"cuCtxGetDevice", Device);
            let attr = sym!(l, c"cuDeviceGetAttribute", Attr);
            probe_device(dev, attr)?;
            let mut owner = Self {
                launch: sym!(l, c"cuLaunchKernel", Launch),
                unload: sym!(l, c"cuModuleUnload", Unload),
                copy: sym!(l, c"cuMemcpyAsync", Copy),
                attr: sym!(l, c"cuFuncSetAttribute", FunctionAttr),
                library: Some(l),
                module: None,
                functions: Vec::new(),
            };
            owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
            if let Err(e) = owner.load_functions(load, get, ptx, entries) {
                return combine(Err(e), owner.close());
            }
            Ok(owner)
        }
        fn load_functions(
            &mut self,
            load: Load,
            get: Function,
            ptx: &'static [u8],
            entries: &'static [&'static CStr],
        ) -> Result<()> {
            let mut m = std::ptr::null_mut();
            // SAFETY: arch_ptx::image yields the 'static, NUL-terminated PTX (NUL checked at entry; sm86 companions
            // come from sealed_ptx::pinned which re-checks it); `m` is a valid out-pointer and the driver is done
            // with the image on return.
            check("cuModuleLoadData", unsafe { load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
            if m.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleLoadData"));
            }
            self.module = Some(m as usize);
            for n in entries {
                self.push_function(get, m, n)?;
            }
            Ok(())
        }
        fn push_function(&mut self, get: Function, m: *mut c_void, n: &CStr) -> Result<()> {
            let mut f = std::ptr::null_mut();
            // SAFETY: the module handle was loaded just above and is still owned by `self`; the entry name is a
            // 'static NUL-terminated literal; the function out-pointer is valid.
            check("cuModuleGetFunction", unsafe { get(&mut f, m, n.as_ptr()) })?;
            if f.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
            }
            self.functions.push(f as usize);
            Ok(())
        }
        pub(crate) fn info(&self) -> Result<(usize, u32)> {
            let l = self.library.as_ref().ok_or(Error::ContextPoisoned)?;
            let device = sym!(l, c"cuCtxGetDevice", Device);
            let attr = sym!(l, c"cuDeviceGetAttribute", Attr);
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            let mut d = 0;
            check("cuCtxGetDevice", unsafe { device(&mut d) })?;
            let mut sms = 0;
            let mut shared = 0;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuDeviceGetAttribute(SM)", unsafe { attr(&mut sms, 16, d) })?;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuDeviceGetAttribute(shared optin)", unsafe { attr(&mut shared, 97, d) })?;
            if sms <= 0 || sms > 4096 || shared <= 0 {
                return Err(Error::InvalidDriverValue("MTP MMQ device geometry"));
            }
            Ok((crate::arch_ptx::forced_sms(sms as u32) as usize, shared as u32))
        }
        pub(crate) fn launch(
            &self,
            index: usize,
            grid: [u32; 3],
            block: [u32; 3],
            shared: u32,
            stream: usize,
            args: &mut Arguments,
        ) -> Result<()> {
            let geometry = Geometry { grid, block, shared, stream };
            geometry.validate()?;
            let f = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
            args.fill_pointers();
            self.set_shared(f, shared)?;
            self.submit(f, &geometry, args)
        }
        fn set_shared(&self, f: usize, shared: u32) -> Result<()> {
            // SAFETY: the function handle belongs to this live module and the context is current (caller holds
            // `Context::enter`); attribute id and value are plain integers.
            if shared != 0 {
                check("cuFuncSetAttribute", unsafe { (self.attr)(f as *mut c_void, 8, shared as i32) })?;
            }
            Ok(())
        }
        fn submit(&self, f: usize, geometry: &Geometry, args: &mut Arguments) -> Result<()> {
            let Geometry { grid, block, shared, stream } = *geometry;
            // SAFETY: the function belongs to the module this owner still holds (unloaded only by close_inner/Drop);
            // `stream` is a handle of a live stream owner that is synchronized before it is destroyed; every pointer
            // in `pointers` was rebuilt just above to point into the boxed, never-resized argument storage with the
            // size/type the kernel's .param declares; the driver copies the parameter bytes during this call (also
            // under stream capture), so the storage need not outlive it. Argument/PTX parameter agreement is a
            // producer contract checked by the GPU parity tests, not here.
            check("cuLaunchKernel", unsafe {
                (self.launch)(
                    f as *mut c_void,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared,
                    stream as *mut c_void,
                    args.pointers.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        // Addresses are derived only by this producer from actual whole owners.
        pub(crate) fn copy(&self, dst: u64, src: u64, n: usize, stream: usize) -> Result<()> {
            if n == 0 || stream == 0 || dst == 0 || src == 0 {
                return Err(Error::InvalidSize);
            }
            // SAFETY: dst/src are device or mapped-host (UVA) addresses the producer derived from whole owners with
            // checked extents (checked_subspan / MappedOwner::address); n > 0 and the stream is non-zero. The copy is
            // asynchronous: both owners must outlive the stream drain (graph resources / Context::synchronize on every
            // close path).
            check("cuMemcpyAsync", unsafe { (self.copy)(dst, src, n, stream as *mut c_void) })
        }
        pub(crate) fn close(mut self) -> Result<()> {
            self.close_inner()
        }
        fn close_inner(&mut self) -> Result<()> {
            if let Some(m) = self.module.take() {
                // SAFETY: the handle was loaded by this owner and is taken (Option::take) so it is unloaded at most
                // once; on failure the library is forgotten so the stored fn pointers stay valid. Callers drain the
                // stream first; unload is not a fence.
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
    pub(crate) fn info(&self) -> Result<(usize, u32)> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: [u32; 3], _: [u32; 3], _: u32, _: usize, _: &mut Arguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self, _: u64, _: u64, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
