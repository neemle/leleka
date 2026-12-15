//! Private fixed Original OriginalVerify CUDA ABI. No public pointers or symbol names.
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
type Load = unsafe extern "C" fn(*mut Handle, *const c_void) -> i32;
type Destroy = unsafe extern "C" fn(Handle) -> i32;
type Function = unsafe extern "C" fn(*mut Handle, Handle, *const i8) -> i32;
type Launch =
    unsafe extern "C" fn(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void) -> i32;
type SetAttr = unsafe extern "C" fn(Handle, i32, i32) -> i32;
type DeviceOf = unsafe extern "C" fn(*mut i32) -> i32;
type DeviceAttr = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
/// `Words` is one by-value kernel struct parameter (e.g. `GrMulti`): its bytes are the little-endian u64 words.
pub(crate) enum Arg {
    Address(u64),
    I32(i32),
    I64(i64),
    U64(u64),
    F32(f32),
    Words(Box<[u64]>),
}
impl Arg {
    fn pointer(&mut self) -> *mut c_void {
        match self {
            Self::Address(v) | Self::U64(v) => (v as *mut u64).cast(),
            Self::I32(v) => (v as *mut i32).cast(),
            Self::I64(v) => (v as *mut i64).cast(),
            Self::F32(v) => (v as *mut f32).cast(),
            Self::Words(v) => v.as_mut_ptr().cast(),
        }
    }
}
/// `cluster` > 0: launched with `cuLaunchKernelEx` as a thread-block cluster of that many CTAs along x (sm_90+, row
/// 2.5); 0: `cuLaunchKernel`.
pub(crate) struct Command {
    pub name: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub cluster: u32,
    args: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Command {
    pub(crate) fn abi_bytes(&self) -> Result<usize> {
        self.args
            .len()
            .checked_mul(std::mem::size_of::<Arg>())
            .and_then(|n| {
                self.pointers.capacity().checked_mul(std::mem::size_of::<*mut c_void>()).and_then(|m| n.checked_add(m))
            })
            .ok_or(Error::InvalidSize)
    }
    pub(crate) fn new(
        name: &'static str,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Vec<Arg>,
    ) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(args.len()).map_err(|_| Error::HostAllocation)?;
        Ok(Self { name, grid, block, shared, cluster: 0, args: args.into_boxed_slice(), pointers })
    }
    pub(crate) fn with_cluster(mut self, cluster: u32) -> Self {
        self.cluster = cluster;
        self
    }
}
struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
}
pub(crate) struct Module {
    library: Option<Library>,
    handle: Option<usize>,
    functions: Vec<(&'static str, usize)>,
    launch: Launch,
    launch_ex: Option<crate::launch_ex::LaunchEx>,
    unload: Destroy,
    set_attr: SetAttr,
    device: DeviceOf,
    device_attr: DeviceAttr,
}
fn check(op: &'static str, c: i32) -> Result<()> {
    if c == 0 { Ok(()) } else { Err(Error::Driver { operation: op, code: c }) }
}
impl Module {
    pub(crate) fn load(ptx: &'static [u8], entries: &[&'static str]) -> Result<Self> {
        if ptx.last() != Some(&0) || entries.is_empty() {
            return Err(Error::InvalidDriverValue("OriginalVerify sealed PTX"));
        }
        let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
        if library.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        let (load, function, mut owner) = Self::bind(library)?;
        owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
        if let Err(primary) = owner.load_functions(load, function, ptx, entries) {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    /// Resolves every driver symbol of the module ABI; returns the two load entry points and the empty module owner.
    fn bind(library: Library) -> Result<(Load, Function, Self)> {
        fn sym(l: &Library, n: &'static CStr) -> Result<Handle> {
            let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
            if p.is_null() { Err(Error::MissingSymbol(n.to_str().unwrap_or("OriginalVerify ABI"))) } else { Ok(p) }
        }
        macro_rules! symbol {
            ($n:literal,$t:ty) => {
                unsafe { std::mem::transmute::<Handle, $t>(sym(&library, $n)?) }
            };
        }
        let load = symbol!(c"cuModuleLoadData", Load);
        let function = symbol!(c"cuModuleGetFunction", Function);
        let launch_ex = sym(&library, c"cuLaunchKernelEx")
            .ok()
            .map(|p| unsafe { std::mem::transmute::<Handle, crate::launch_ex::LaunchEx>(p) });
        let owner = Self {
            launch: symbol!(c"cuLaunchKernel", Launch),
            launch_ex,
            unload: symbol!(c"cuModuleUnload", Destroy),
            set_attr: symbol!(c"cuFuncSetAttribute", SetAttr),
            device: symbol!(c"cuCtxGetDevice", DeviceOf),
            device_attr: symbol!(c"cuDeviceGetAttribute", DeviceAttr),
            library: Some(library),
            handle: None,
            functions: Vec::new(),
        };
        Ok((load, function, owner))
    }
    fn load_functions(
        &mut self,
        load: Load,
        function: Function,
        ptx: &'static [u8],
        entries: &[&'static str],
    ) -> Result<()> {
        let mut h = std::ptr::null_mut();
        check("cuModuleLoadData", unsafe { load(&mut h, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
        if h.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleLoadData"));
        }
        self.handle = Some(h as usize);
        for &name in entries {
            let c = std::ffi::CString::new(name).map_err(|_| Error::InvalidSize)?;
            let mut f = std::ptr::null_mut();
            check("cuModuleGetFunction", unsafe { function(&mut f, h, c.as_ptr()) })?;
            if f.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
            }
            self.functions.push((name, f as usize));
        }
        Ok(())
    }
    pub(crate) fn admit(&self, c: &Command) -> Result<()> {
        if self.handle.is_none()
            || !self.functions.iter().any(|(n, _)| *n == c.name)
            || c.grid.contains(&0)
            || c.block.contains(&0)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub(crate) fn launch(&self, stream: usize, c: &mut Command) -> Result<()> {
        self.admit(c)?;
        let f = self.functions.iter().find(|(n, _)| *n == c.name).ok_or(Error::UnsupportedQwenOperation)?.1;
        c.pointers.clear();
        for arg in c.args.iter_mut() {
            c.pointers.push(arg.pointer());
        }
        if c.cluster > 0 {
            return self.launch_cluster(f, stream, c);
        }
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
    fn launch_cluster(&self, f: usize, stream: usize, c: &mut Command) -> Result<()> {
        let launch_ex = self.launch_ex.ok_or(Error::MissingSymbol("cuLaunchKernelEx"))?;
        if !c.grid[0].is_multiple_of(c.cluster) {
            return Err(Error::InvalidQwenShape);
        }
        let mut attribute = crate::launch_ex::LaunchAttribute::cluster_x(c.cluster);
        let config = crate::launch_ex::LaunchConfig {
            grid: c.grid,
            block: c.block,
            smem: c.shared,
            stream: stream as Handle,
            attrs: &mut attribute,
            num_attrs: 1,
        };
        check("cuLaunchKernelEx", unsafe {
            launch_ex(&config, f as Handle, c.pointers.as_mut_ptr(), std::ptr::null_mut())
        })
    }
    /// `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` of one loaded entry (Original sets it once
    /// before any launch/capture for kernels that stage more than 48 KiB).
    pub(crate) fn set_max_dynamic_shared(&self, name: &str, bytes: usize) -> Result<()> {
        let f = self.functions.iter().find(|(n, _)| *n == name).ok_or(Error::UnsupportedQwenOperation)?.1;
        check("cuFuncSetAttribute", unsafe {
            (self.set_attr)(f as Handle, 8, i32::try_from(bytes).map_err(|_| Error::InvalidSize)?)
        })
    }
    /// `cuDeviceGetAttribute` of the context's current device (97 = max shared per block opt-in, 8 = per block, 75/76
    /// = cc).
    pub(crate) fn device_attribute(&self, attribute: i32) -> Result<i32> {
        let mut device = 0;
        check("cuCtxGetDevice", unsafe { (self.device)(&mut device) })?;
        let mut value = 0;
        check("cuDeviceGetAttribute", unsafe { (self.device_attr)(&mut value, attribute, device) })?;
        Ok(value)
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if let Some(h) = self.handle.take() {
            let result = check("cuModuleUnload", unsafe { (self.unload)(h as Handle) });
            if result.is_err() {
                if let Some(l) = self.library.take() {
                    std::mem::forget(l);
                }
            }
            result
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
