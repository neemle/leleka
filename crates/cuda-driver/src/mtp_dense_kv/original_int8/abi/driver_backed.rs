//! `Library` (libcuda) and `Module` of the MTP original int8 path: load the module, bind its entries and launch.
//! Built only with the `cuda-driver` feature on 64-bit Linux and Windows; `mtp_original_int8_ffi.rs` declares stub
//! types for every other build.

use super::{Arg, Arguments, CStr, Error, LaunchDims, LaunchShape, Result, c_void, combine};
type Load = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type Function = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> i32;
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
            // SAFETY: self.0 is the non-null handle returned by this type's own dlopen; it is closed exactly
            // once, here.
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
fn open_libcuda() -> Library {
    // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and
    // null-checked next.
    Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) })
}
fn probe_device(l: &Library) -> Result<()> {
    let dev = sym!(l, c"cuCtxGetDevice", Device);
    let attr = sym!(l, c"cuDeviceGetAttribute", Attr);
    let mut device = 0;
    // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
    // `Context::enter` (module load / geometry probes are never called without it).
    check("cuCtxGetDevice", unsafe { dev(&mut device) })?;
    let major = device_attribute(attr, device, 75, "cuDeviceGetAttribute")?;
    let shared = device_attribute(attr, device, 8, "cuDeviceGetAttribute")?;
    if major < 8 || shared < 45584 {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(())
}
fn device_attribute(attr: Attr, device: i32, key: i32, name: &'static str) -> Result<i32> {
    let mut value = 0;
    // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
    // `Context::enter` (module load / geometry probes are never called without it).
    check(name, unsafe { attr(&mut value, key, device) })?;
    Ok(value)
}
fn check_launch_geometry(grid: [u32; 3], block: [u32; 3], shared: u32, stream: usize) -> Result<()> {
    if grid.contains(&0)
        || !matches!(block, [64, 1, 1] | [128, 1, 1] | [256, 1, 1] | [1024, 1, 1] | [32, 4, 1])
        || !matches!(shared, 0 | 45584)
        || stream == 0
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
fn rebuild_pointers(args: &mut Arguments) {
    args.pointers.clear();
    for v in &mut args.values {
        args.pointers.push(match v {
            Arg::U64(x) => (x as *mut u64).cast(),
            Arg::I32(x) => (x as *mut i32).cast(),
            Arg::I64(x) => (x as *mut i64).cast(),
            Arg::F32(x) => (x as *mut f32).cast(),
        });
    }
}
pub(crate) struct Module {
    library: Option<Library>,
    module: Option<usize>,
    functions: Vec<usize>,
    launch: Launch,
    unload: Unload,
    copy: Copy,
}
impl Module {
    pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
        if ptx.windows(8).any(|w| w == b"UNSEALED") || ptx.last() != Some(&0) {
            return Err(Error::UnsupportedQwenOperation);
        }
        let l = open_libcuda();
        if l.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        let load = sym!(l, c"cuModuleLoadData", Load);
        let get = sym!(l, c"cuModuleGetFunction", Function);
        probe_device(&l)?;
        let mut owner = Self::bind(l)?;
        owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
        if let Err(e) = owner.load_entries(ptx, entries, (load, get)) {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    fn bind(l: Library) -> Result<Self> {
        Ok(Self {
            launch: sym!(l, c"cuLaunchKernel", Launch),
            unload: sym!(l, c"cuModuleUnload", Unload),
            copy: sym!(l, c"cuMemcpyAsync", Copy),
            library: Some(l),
            module: None,
            functions: Vec::new(),
        })
    }
    fn load_entries(
        &mut self,
        ptx: &'static [u8],
        entries: &'static [&'static CStr],
        (load, get): (Load, Function),
    ) -> Result<()> {
        let mut m = std::ptr::null_mut();
        // SAFETY: arch_ptx::image yields the 'static, NUL-terminated PTX (NUL checked at entry; sm86
        // companions come from sealed_ptx::pinned which re-checks it); `m` is a valid out-pointer and the
        // driver is done with the image on return.
        check("cuModuleLoadData", unsafe { load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
        if m.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleLoadData"));
        }
        self.module = Some(m as usize);
        for n in entries {
            let mut f = std::ptr::null_mut();
            // SAFETY: the module handle was loaded just above and is still owned by `owner`; the entry name
            // is a 'static NUL-terminated literal; the function out-pointer is valid.
            check("cuModuleGetFunction", unsafe { get(&mut f, m, n.as_ptr()) })?;
            if f.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
            }
            self.functions.push(f as usize);
        }
        Ok(())
    }
    pub(crate) fn launch(&self, index: usize, shape: LaunchShape, stream: usize, args: &mut Arguments) -> Result<()> {
        let LaunchShape { dims: LaunchDims { grid, block }, shared } = shape;
        check_launch_geometry(grid, block, shared, stream)?;
        let f = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
        rebuild_pointers(args);
        self.launch_raw(f, shape, stream, args)
    }
    fn launch_raw(&self, f: usize, shape: LaunchShape, stream: usize, args: &mut Arguments) -> Result<()> {
        let LaunchShape { dims: LaunchDims { grid, block }, shared } = shape;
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
        // asynchronous: both owners must outlive the stream drain (graph resources / Context::synchronize on
        // every close path).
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
