//! Private fixed Original NativeHead CUDA ABI. No public pointers or symbol names.
use crate::{Error, Result, SamplerParams, combine};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
type Load = unsafe extern "C" fn(*mut Handle, *const c_void) -> i32;
type Destroy = unsafe extern "C" fn(Handle) -> i32;
type Function = unsafe extern "C" fn(*mut Handle, Handle, *const i8) -> i32;
type Launch =
    unsafe extern "C" fn(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void) -> i32;
pub(super) enum Arg {
    Address(u64),
    I32(i32),
    I64(i64),
    U64(u64),
    Params(SamplerParams),
}
impl Arg {
    fn pointer(&mut self) -> *mut c_void {
        match self {
            Self::Address(v) | Self::U64(v) => (v as *mut u64).cast(),
            Self::I32(v) => (v as *mut i32).cast(),
            Self::I64(v) => (v as *mut i64).cast(),
            Self::Params(v) => (v as *mut SamplerParams).cast(),
        }
    }
}
pub(super) struct Command {
    pub name: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    args: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Command {
    pub(super) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.args.len() * std::mem::size_of::<Arg>()
            + self.pointers.capacity() * std::mem::size_of::<*mut c_void>()
    }
    pub(super) fn new(
        name: &'static str,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Vec<Arg>,
    ) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(args.len()).map_err(|_| Error::HostAllocation)?;
        Ok(Self { name, grid, block, shared, args: args.into_boxed_slice(), pointers })
    }
}
struct Library(Handle);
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
pub(super) struct Module {
    library: Option<Library>,
    handle: Option<usize>,
    functions: Vec<(&'static str, usize)>,
    launch: Launch,
    unload: Destroy,
}
fn check(op: &'static str, c: i32) -> Result<()> {
    if c == 0 { Ok(()) } else { Err(Error::Driver { operation: op, code: c }) }
}
fn open_library() -> Result<Library> {
    // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and
    // null-checked next.
    let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
    if library.0.is_null() {
        return Err(Error::LibraryUnavailable);
    }
    Ok(library)
}
fn sym(l: &Library, n: &'static CStr) -> Result<Handle> {
    // SAFETY: the handle is a live dlopen handle and the symbol name is a NUL-terminated literal; null is rejected
    // right below.
    let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
    if p.is_null() { Err(Error::MissingSymbol(n.to_str().unwrap_or("NativeHead ABI"))) } else { Ok(p) }
}
macro_rules! symbol {
    ($l:expr, $n:literal, $t:ty) => {
        // SAFETY: p is the non-null address of the named libcuda export and the target type is that export's C
        // signature (a plain pointer-sized fn pointer on 64-bit Linux, the only target this module is compiled for).
        unsafe { std::mem::transmute::<Handle, $t>(sym($l, $n)?) }
    };
}
impl Module {
    pub(super) fn load(ptx: &'static [u8], entries: &'static [&'static str]) -> Result<Self> {
        if ptx.last() != Some(&0) || entries.is_empty() {
            return Err(Error::InvalidDriverValue("NativeHead sealed PTX"));
        }
        let library = open_library()?;
        let load = symbol!(&library, c"cuModuleLoadData", Load);
        let function = symbol!(&library, c"cuModuleGetFunction", Function);
        let mut owner = Self {
            launch: symbol!(&library, c"cuLaunchKernel", Launch),
            unload: symbol!(&library, c"cuModuleUnload", Destroy),
            library: Some(library),
            handle: None,
            functions: Vec::new(),
        };
        owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
        if let Err(primary) = owner.load_entries(load, function, ptx, entries) {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    fn load_entries(
        &mut self,
        load: Load,
        function: Function,
        ptx: &'static [u8],
        entries: &'static [&'static str],
    ) -> Result<()> {
        let mut h = std::ptr::null_mut();
        // SAFETY: arch_ptx::image yields the 'static, NUL-terminated PTX (NUL checked at entry; sm86 companions come
        // from sealed_ptx::pinned which re-checks it); `m` is a valid out-pointer and the driver is done with the
        // image on return.
        check("cuModuleLoadData", unsafe { load(&mut h, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
        if h.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleLoadData"));
        }
        self.handle = Some(h as usize);
        for &name in entries {
            self.push_entry(function, h, name)?;
        }
        Ok(())
    }
    fn push_entry(&mut self, function: Function, h: Handle, name: &'static str) -> Result<()> {
        let c = std::ffi::CString::new(name).map_err(|_| Error::InvalidSize)?;
        let mut f = std::ptr::null_mut();
        // SAFETY: the module handle was loaded just above and is still owned by `self`; the entry name is a 'static
        // NUL-terminated literal; the function out-pointer is valid.
        check("cuModuleGetFunction", unsafe { function(&mut f, h, c.as_ptr()) })?;
        if f.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
        }
        self.functions.push((name, f as usize));
        Ok(())
    }
    pub(super) fn admit(&self, c: &Command) -> Result<()> {
        if self.handle.is_none()
            || !self.functions.iter().any(|(n, _)| *n == c.name)
            || c.grid.contains(&0)
            || c.block.contains(&0)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub(super) fn launch(&self, stream: usize, c: &mut Command) -> Result<()> {
        self.admit(c)?;
        let f = self.functions.iter().find(|(n, _)| *n == c.name).ok_or(Error::UnsupportedQwenOperation)?.1;
        c.pointers.clear();
        for arg in c.args.iter_mut() {
            c.pointers.push(arg.pointer());
        }
        self.launch_raw(f, stream, c)
    }
    fn launch_raw(&self, f: usize, stream: usize, c: &mut Command) -> Result<()> {
        // SAFETY: the function belongs to the module this owner still holds (unloaded only by close_inner/Drop);
        // `stream` is a handle of a live stream owner that is synchronized before it is destroyed; every pointer in
        // `pointers` was rebuilt just above to point into the boxed, never-resized argument storage with the size/type
        // the kernel's .param declares; the driver copies the parameter bytes during this call (also under stream
        // capture), so the storage need not outlive it. Argument/PTX parameter agreement is a producer contract checked
        // by the GPU parity tests, not here.
        check("cuLaunchKernel", unsafe {
            (self.launch)(
                f as Handle,
                c.grid[0],
                c.grid[1],
                c.grid[2],
                c.block[0],
                c.block[1],
                c.block[2],
                c.shared,
                stream as Handle,
                c.pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        let Some(h) = self.handle.take() else {
            return Ok(());
        };
        // SAFETY: the handle was loaded by this owner and is taken (Option::take) so it is unloaded at most once;
        // on failure the library is forgotten so the stored fn pointers stay valid. Callers drain the stream first;
        // unload is not a fence.
        let result = check("cuModuleUnload", unsafe { (self.unload)(h as Handle) });
        if result.is_err() {
            self.forget_library();
        }
        result
    }
    fn forget_library(&mut self) {
        if let Some(l) = self.library.take() {
            std::mem::forget(l);
        }
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
