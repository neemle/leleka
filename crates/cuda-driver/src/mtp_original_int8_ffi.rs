//! Private fixed-symbol ABI for literal Original MTP ring/tail assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
}
pub(crate) struct Arguments {
    values: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Arguments {
    pub(crate) fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.values.len() * std::mem::size_of::<Arg>()
            + self.pointers.capacity() * std::mem::size_of::<*mut c_void>()
    }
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
            if major < 8 || shared < 45584 {
                return Err(Error::UnsupportedQwenOperation);
            }
            let mut owner = Self {
                launch: sym!(l, c"cuLaunchKernel", Launch),
                unload: sym!(l, c"cuModuleUnload", Unload),
                copy: sym!(l, c"cuMemcpyAsync", Copy),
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
        pub(crate) fn launch(
            &self,
            index: usize,
            grid: [u32; 3],
            block: [u32; 3],
            shared: u32,
            stream: usize,
            args: &mut Arguments,
        ) -> Result<()> {
            if grid.contains(&0)
                || !matches!(
                    block,
                    [64, 1, 1] | [128, 1, 1] | [256, 1, 1] | [1024, 1, 1] | [32, 4, 1]
                )
                || !matches!(shared, 0 | 45584)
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
                });
            }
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
            check("cuMemcpyAsync", unsafe {
                (self.copy)(dst, src, n, stream as *mut c_void)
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
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        _: usize,
        _: [u32; 3],
        _: [u32; 3],
        _: u32,
        _: usize,
        _: &mut Arguments,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self, _: u64, _: u64, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}

const HOST_BYTES: usize = 276_825_088; // Original payload + four256B cursor alignment allowances.
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod host_enabled {
    use super::*;
    use std::ffi::c_void;
    type Alloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
    type Address = unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> i32;
    type Free = unsafe extern "C" fn(*mut c_void) -> i32;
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
    fn check(op: &'static str, n: i32) -> Result<()> {
        if n == 0 {
            Ok(())
        } else {
            Err(Error::Driver {
                operation: op,
                code: n,
            })
        }
    }
    macro_rules! sym {
        ($l:ident,$s:literal,$t:ty) => {{
            let p = unsafe { libc::dlsym($l.0, $s.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($s.to_str().expect("fixed ABI")));
            }
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    pub(crate) struct MappedOwner {
        library: Option<Library>,
        host: Option<usize>,
        alias: u64,
        free: Free,
        bytes: usize,
    }
    impl MappedOwner {
        pub(crate) fn new() -> Result<Self> {
            Self::new_sized(HOST_BYTES)
        }
        pub(crate) fn new_sized(bytes: usize) -> Result<Self> {
            Self::new_inner(bytes, None)
        }
        pub(crate) fn new_for_state(c: &crate::Context<'_>, bytes: usize) -> Result<Self> {
            Self::new_inner(bytes, Some(c))
        }
        fn new_inner(bytes: usize, context: Option<&crate::Context<'_>>) -> Result<Self> {
            if !matches!(bytes, 20 | 96 | HOST_BYTES) {
                return Err(Error::InvalidSize);
            }
            let library = Library(unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            });
            if library.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let alloc = sym!(library, c"cuMemHostAlloc", Alloc);
            let address = sym!(library, c"cuMemHostGetDevicePointer_v2", Address);
            let free = sym!(library, c"cuMemFreeHost", Free);
            let mut ptr = std::ptr::null_mut();
            check("cuMemHostAlloc", unsafe { alloc(&mut ptr, bytes, 3) })?;
            if ptr.is_null() {
                return Err(Error::InvalidDriverValue("cuMemHostAlloc"));
            }
            let mut owner = Self {
                library: Some(library),
                host: Some(ptr as usize),
                alias: 0,
                free,
                bytes,
            };
            let op = check("cuMemHostGetDevicePointer_v2", unsafe {
                address(&mut owner.alias, ptr, 0)
            });
            if let Err(primary) = op {
                if owner.close().is_err() {
                    if let Some(c) = context {
                        c.poison();
                        c.retain_driver();
                    }
                }
                return Err(primary);
            }
            if owner.alias == 0 || owner.alias % 256 != 0 || owner.host.is_none_or(|p| p % 256 != 0)
            {
                if owner.close().is_err() {
                    if let Some(c) = context {
                        c.poison();
                        c.retain_driver();
                    }
                }
                return Err(Error::InvalidDriverValue("mapped-host-alignment"));
            }
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
            } // initialized final whole owner; never resized.
            Ok(owner)
        }
        /// Literal qsa_state_zero on the caller's checked whole state spans.
        /// Context is entered by the owning state; legacy default stream exactly.
        pub(crate) fn zero_state(&self, destination: u64, bytes: usize) -> Result<()> {
            if destination == 0 || bytes == 0 || self.host.is_none() {
                return Err(Error::InvalidSize);
            }
            type Zero = unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> i32;
            let library = self.library.as_ref().ok_or(Error::ContextPoisoned)?;
            let zero = sym!(library, c"cuMemsetD8Async", Zero);
            check("cuMemsetD8Async", unsafe {
                zero(destination, 0, bytes, std::ptr::null_mut())
            })
        }
        pub(crate) fn bytes(&self) -> usize {
            self.bytes
        }
        pub(crate) fn address(&self, offset: usize, n: usize) -> Result<u64> {
            self.range(offset, n)?;
            self.alias
                .checked_add(offset as u64)
                .ok_or(Error::InvalidSize)
        }
        fn range(&self, o: usize, n: usize) -> Result<usize> {
            let p = self.host.ok_or(Error::ContextPoisoned)?;
            if n == 0 || o.checked_add(n).is_none_or(|e| e > self.bytes) {
                return Err(Error::InvalidSize);
            }
            p.checked_add(o).ok_or(Error::InvalidSize)
        }
        pub(crate) fn write(&mut self, o: usize, b: &[u8]) -> Result<()> {
            let p = self.range(o, b.len())?;
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), p as *mut u8, b.len());
            }
            Ok(())
        }
        /// CPU access only after the real producer stream drained.
        pub(crate) fn read_into(&self, o: usize, b: &mut [u8]) -> Result<()> {
            let p = self.range(o, b.len())?;
            unsafe {
                std::ptr::copy_nonoverlapping(p as *const u8, b.as_mut_ptr(), b.len());
            }
            Ok(())
        }
        pub(crate) fn close(&mut self) -> Result<()> {
            if let Some(p) = self.host {
                check("cuMemFreeHost", unsafe { (self.free)(p as *mut c_void) })?;
                self.host = None;
                self.alias = 0;
            }
            Ok(())
        }
    }
    impl Drop for MappedOwner {
        fn drop(&mut self) {
            if self.host.is_some()
                && let Some(l) = self.library.take()
            {
                std::mem::forget(l);
            } /* unknown/unclosed DMA owner intentionally retained, never hostfree on uncertainty */
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub(crate) use host_enabled::MappedOwner;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) struct MappedOwner;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
impl MappedOwner {
    pub(crate) fn new() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn new_sized(_: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn new_for_state(_: &crate::Context<'_>, _: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn zero_state(&self, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn bytes(&self) -> usize {
        HOST_BYTES
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read_into(&self, _: usize, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
