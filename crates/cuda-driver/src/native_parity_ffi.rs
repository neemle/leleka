//! Closed Original benchmark CUDA ABI; callers retain all operand owners.
use crate::{Error, Result};
use std::ffi::{CStr, c_void};
type Handle = *mut c_void;
type Create = unsafe extern "C" fn(*mut Handle, u32) -> i32;
type Call = unsafe extern "C" fn(Handle) -> i32;
type Load = unsafe extern "C" fn(*mut Handle, *const c_void) -> i32;
type Function = unsafe extern "C" fn(*mut Handle, Handle, *const i8) -> i32;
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
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Layout {
    pub gu: i32,
    pub down: i32,
    pub h: i64,
    pub ff: i64,
    pub gu_row: u64,
    pub down_row: u64,
    pub up: u64,
    pub d: u64,
    pub bytes: u64,
}
pub(crate) enum Arg {
    Address(u64),
    I32(i32),
    I64(i64),
    U64(u64),
    Layout(Layout),
}
impl Arg {
    fn pointer(&mut self) -> *mut c_void {
        match self {
            Self::Address(x) | Self::U64(x) => (x as *mut u64).cast(),
            Self::I32(x) => (x as *mut i32).cast(),
            Self::I64(x) => (x as *mut i64).cast(),
            Self::Layout(x) => (x as *mut Layout).cast(),
        }
    }
}
pub(crate) struct Command {
    pub name: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    args: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Command {
    pub(crate) fn new(
        name: &'static str,
        grid: [u32; 3],
        block: [u32; 3],
        args: Vec<Arg>,
    ) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(args.len())
            .map_err(|_| Error::HostAllocation)?;
        Ok(Self {
            name,
            grid,
            block,
            args: args.into_boxed_slice(),
            pointers,
        })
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
pub(crate) struct Api {
    _library: Library,
    create: Create,
    destroy: Call,
    sync: Call,
    load: Load,
    unload: Call,
    function: Function,
    launch: Launch,
}
fn check(op: &'static str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Driver {
            operation: op,
            code,
        })
    }
}
impl Api {
    pub(crate) fn load() -> Result<Self> {
        let l = Library(unsafe {
            libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
        });
        if l.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        fn symbol(l: &Library, n: &'static CStr) -> Result<Handle> {
            let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
            if p.is_null() {
                Err(Error::MissingSymbol(
                    n.to_str().unwrap_or("native parity ABI"),
                ))
            } else {
                Ok(p)
            }
        }
        macro_rules! sym {
            ($n:literal,$ty:ty) => {
                unsafe { std::mem::transmute::<Handle, $ty>(symbol(&l, $n)?) }
            };
        }
        Ok(Self {
            create: sym!(c"cuStreamCreate", Create),
            destroy: sym!(c"cuStreamDestroy_v2", Call),
            sync: sym!(c"cuStreamSynchronize", Call),
            load: sym!(c"cuModuleLoadData", Load),
            unload: sym!(c"cuModuleUnload", Call),
            function: sym!(c"cuModuleGetFunction", Function),
            launch: sym!(c"cuLaunchKernel", Launch),
            _library: l,
        })
    }
    pub(crate) fn create(&self) -> Result<usize> {
        let mut s = std::ptr::null_mut();
        check("cuStreamCreate", unsafe { (self.create)(&mut s, 0) })?;
        if s.is_null() {
            Err(Error::InvalidDriverValue("cuStreamCreate"))
        } else {
            Ok(s as usize)
        }
    }
    pub(crate) fn module(&self, ptx: &[u8]) -> Result<usize> {
        if ptx.last() != Some(&0) {
            return Err(Error::InvalidDriverValue("native parity PTX NUL"));
        }
        let mut m = std::ptr::null_mut();
        check("cuModuleLoadData", unsafe {
            (self.load)(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        if m.is_null() {
            Err(Error::InvalidDriverValue("cuModuleLoadData"))
        } else {
            Ok(m as usize)
        }
    }
    pub(crate) fn function(&self, module: usize, name: &CStr) -> Result<usize> {
        let mut f = std::ptr::null_mut();
        check("cuModuleGetFunction", unsafe {
            (self.function)(&mut f, module as Handle, name.as_ptr())
        })?;
        if f.is_null() {
            Err(Error::InvalidDriverValue("cuModuleGetFunction"))
        } else {
            Ok(f as usize)
        }
    }
    pub(crate) fn launch(&self, function: usize, stream: usize, c: &mut Command) -> Result<()> {
        c.pointers.clear();
        for a in c.args.iter_mut() {
            c.pointers.push(a.pointer());
        }
        check("cuLaunchKernel", unsafe {
            (self.launch)(
                function as Handle,
                c.grid[0],
                c.grid[1],
                c.grid[2],
                c.block[0],
                c.block[1],
                c.block[2],
                0,
                stream as Handle,
                c.pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(crate) fn sync(&self, s: usize) -> Result<()> {
        check("cuStreamSynchronize", unsafe { (self.sync)(s as Handle) })
    }
    pub(crate) fn destroy(&self, s: usize) -> Result<()> {
        check("cuStreamDestroy_v2", unsafe { (self.destroy)(s as Handle) })
    }
    pub(crate) fn unload(&self, m: usize) -> Result<()> {
        check("cuModuleUnload", unsafe { (self.unload)(m as Handle) })
    }
}
