//! Private fixed mapped-host allocation. Caller holds actual Context and drains before CPU access/free.
use crate::{Error, Result};

#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod enabled {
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
    pub(crate) struct MappedAllocation {
        library: Option<Library>,
        host: Option<usize>,
        alias: u64,
        bytes: usize,
        free: Free,
    }
    impl MappedAllocation {
        pub(crate) fn new(bytes: usize) -> Result<Self> {
            if bytes == 0 {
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
                bytes,
                free,
            };
            let op = check("cuMemHostGetDevicePointer_v2", unsafe {
                address(&mut owner.alias, ptr, 0)
            });
            if let Err(primary) = op {
                let _ = owner.close();
                return Err(primary);
            }
            if owner.alias == 0 || owner.alias % 256 != 0 || owner.host.is_none_or(|p| p % 256 != 0)
            {
                let _ = owner.close();
                return Err(Error::InvalidDriverValue("mapped-host-alignment"));
            }
            // NativeEmbed writes the WHOLE source payload; verifier kernels write ALL token outputs before CPU reads.
            // Original does not prezero either allocation.
            Ok(owner)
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
        pub(crate) fn read_i32(&self, n: usize) -> Result<Box<[i32]>> {
            let p = self.range(0, n.checked_mul(4).ok_or(Error::InvalidSize)?)?;
            let mut out = Vec::new();
            out.try_reserve_exact(n)
                .map_err(|_| Error::HostAllocation)?;
            for i in 0..n {
                out.push(unsafe { std::ptr::read_volatile((p as *const i32).add(i)) });
            }
            Ok(out.into_boxed_slice())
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
    impl Drop for MappedAllocation {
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
pub(crate) use enabled::MappedAllocation;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) struct MappedAllocation;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
impl MappedAllocation {
    pub(crate) fn new(_bytes: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read_i32(&self, _n: usize) -> Result<Box<[i32]>> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
