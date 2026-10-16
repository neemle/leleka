//! Private fixed-symbol ABI for literal Original MTP ring/tail assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
    U3([u32;3]),
    Words3([u64;3]),
    Words8([u64;8]),
}
pub(crate) struct Arguments {
    values: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Arguments {
    pub(crate) fn new(values: Vec<Arg>) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(values.len())
            .map_err(|_| Error::HostAllocation)?;
        Ok(Self {
            values: values.into_boxed_slice(),
            pointers,
        })
    }
}
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod enabled {
    use super::*;
    type Load = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
    type Function = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> i32;
    type FunctionAttr = unsafe extern "C" fn(*mut c_void,i32,i32)->i32;
    type Unload = unsafe extern "C" fn(*mut c_void) -> i32;
    type Copy = unsafe extern "C" fn(u64,u64,usize,*mut c_void)->i32;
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
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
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
        copy: Copy,
        attr: FunctionAttr,
    }
    impl Module {
        pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
            if ptx.windows(8).any(|w| w == b"UNSEALED") || ptx.last() != Some(&0) {
                return Err(Error::UnsupportedQwenOperation);
            }
            let l = Library(unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            });
            if l.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let load = sym!(l, c"cuModuleLoadData", Load);
            let get = sym!(l, c"cuModuleGetFunction", Function);
            let dev = sym!(l, c"cuCtxGetDevice", Device);
            let attr = sym!(l, c"cuDeviceGetAttribute", Attr);
            let mut device = 0;
            check("cuCtxGetDevice", unsafe { dev(&mut device) })?;
            let mut major = 0;
            let mut shared = 0;
            check("cuDeviceGetAttribute", unsafe {
                attr(&mut major, 75, device)
            })?;
            check("cuDeviceGetAttribute", unsafe {
                attr(&mut shared, 8, device)
            })?;
            if !crate::arch_ptx::cc_major_ok(major) || shared < 45584 {
                return Err(Error::UnsupportedQwenOperation);
            }
            let mut owner = Self {
                launch: sym!(l, c"cuLaunchKernel", Launch),
                unload: sym!(l, c"cuModuleUnload", Unload),
                copy: sym!(l,c"cuMemcpyAsync",Copy),
                attr: sym!(l,c"cuFuncSetAttribute",FunctionAttr),
                library: Some(l),
                module: None,
                functions: Vec::new(),
            };
            owner
                .functions
                .try_reserve_exact(entries.len())
                .map_err(|_| Error::HostAllocation)?;
            let result = (|| {
                let mut m = std::ptr::null_mut();
                check("cuModuleLoadData", unsafe {
                    load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
                })?;
                if m.is_null() {
                    return Err(Error::InvalidDriverValue("cuModuleLoadData"));
                }
                owner.module = Some(m as usize);
                for n in entries {
                    let mut f = std::ptr::null_mut();
                    check("cuModuleGetFunction", unsafe { get(&mut f, m, n.as_ptr()) })?;
                    if f.is_null() {
                        return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
                    }
                    owner.functions.push(f as usize);
                }
                Ok(())
            })();
            if let Err(e) = result {
                return combine(Err(e), owner.close());
            }
            Ok(owner)
        }
        pub(crate) fn info(&self)->Result<(usize,u32)>{
            let l=self.library.as_ref().ok_or(Error::ContextPoisoned)?;
            let device=sym!(l,c"cuCtxGetDevice",Device);let attr=sym!(l,c"cuDeviceGetAttribute",Attr);
            let mut d=0;check("cuCtxGetDevice",unsafe{device(&mut d)})?;
            let mut sms=0;let mut shared=0;
            check("cuDeviceGetAttribute(SM)",unsafe{attr(&mut sms,16,d)})?;
            check("cuDeviceGetAttribute(shared optin)",unsafe{attr(&mut shared,97,d)})?;
            if sms<=0||sms>4096||shared<=0{return Err(Error::InvalidDriverValue("MTP MMQ device geometry"));}
            Ok((sms as usize,shared as u32))
        }
        pub(crate) fn launch(
            &self,
            index: usize,
            grid: [u32; 3],
            block: [u32;3],
            shared: u32,
            stream: usize,
            args: &mut Arguments,
        ) -> Result<()> {
            if grid.contains(&0)
                || !matches!(block, [64,1,1] | [128,1,1] | [256,1,1] | [1024,1,1] | [32,4,1] | [32,8,1] | [32,1,1])
                || !(shared==0 || [8usize,16,24,32,40,48,64,80,96,112,128].into_iter().any(|j|shared as usize==128*76*4+j*4+(j*144).div_ceil(1024)*1024))
                || stream == 0
            {
                return Err(Error::InvalidQwenShape);
            }
            let f = *self
                .functions
                .get(index)
                .ok_or(Error::UnsupportedQwenOperation)?;
            args.pointers.clear();
            for v in &mut args.values {
                args.pointers.push(match v {
                    Arg::U64(x) => (x as *mut u64).cast(),
                    Arg::I32(x) => (x as *mut i32).cast(),
                    Arg::I64(x) => (x as *mut i64).cast(),
                    Arg::F32(x) => (x as *mut f32).cast(),
                    Arg::U3(x) => x.as_mut_ptr().cast(),
                    Arg::Words3(x) => x.as_mut_ptr().cast(),
                    Arg::Words8(x) => x.as_mut_ptr().cast(),
                });
            }
            if shared != 0 {check("cuFuncSetAttribute",unsafe{(self.attr)(f as *mut c_void,8,shared as i32)})?;}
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
        pub(crate) fn copy(&self,dst:u64,src:u64,n:usize,stream:usize)->Result<()> {
            if n==0 || stream==0 || dst==0 || src==0 { return Err(Error::InvalidSize); }
            check("cuMemcpyAsync",unsafe{(self.copy)(dst,src,n,stream as *mut c_void)})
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
    impl Drop for Module {
        fn drop(&mut self) {
            let _ = self.close_inner();
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub(crate) use enabled::Module;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) struct Module;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
impl Module {
    pub(crate) fn info(&self)->Result<(usize,u32)>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        _: usize,
        _: [u32; 3],
        _: [u32;3],
        _: u32,
        _: usize,
        _: &mut Arguments,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self,_:u64,_:u64,_:usize,_:usize)->Result<()> { Err(Error::UnsupportedPlatform) }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}


