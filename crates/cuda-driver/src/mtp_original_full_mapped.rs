use crate::{Error, Result};
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod mapped_enabled {
    use super::super::physical_layout::Records;
    use super::*;
    use std::{cell::RefCell, ffi::c_void, rc::Rc};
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
        shared: Option<Rc<RefCell<Records>>>,
    }
    impl MappedOwner {
        pub(crate) fn new(max_t: usize, coupled: bool) -> Result<Self> {
            if !(1..=8).contains(&max_t) {
                return Err(Error::InvalidQwenShape);
            }
            let records = max_t * 236 + 384 + if coupled { 64 + 4096 * 4 } else { 0 };
            let bytes = ((records + 255) & !255) + max_t * 40960;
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
                shared: None,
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
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
            } // initialized final whole owner; never resized.
            Ok(owner)
        }
        pub(crate) fn original(max_t: usize, coupled: bool) -> Result<Self> {
            let mut owner = Self::new(max_t, coupled)?;
            let host = owner.host.ok_or(Error::ContextPoisoned)?;
            owner.shared = Some(Rc::new(RefCell::new(Records::borrowed(
                host,
                owner.alias,
                owner.bytes,
            )?)));
            Ok(owner)
        }
        pub(crate) fn shared_original(&self) -> Result<Rc<RefCell<Records>>> {
            self.shared.as_ref().cloned().ok_or(Error::ContextPoisoned)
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
        pub(crate) fn read(&self, o: usize, b: &mut [u8]) -> Result<()> {
            let p = self.range(o, b.len())?;
            for (i, dst) in b.iter_mut().enumerate() {
                *dst = unsafe { std::ptr::read_volatile((p + i) as *const u8) };
            }
            Ok(())
        }
        pub(crate) fn close(&mut self) -> Result<()> {
            if let Some(p) = self.host {
                if self
                    .shared
                    .as_ref()
                    .is_some_and(|shared| Rc::strong_count(shared) > 1)
                {
                    return Err(Error::InvalidQwenShape);
                }
                check("cuMemFreeHost", unsafe { (self.free)(p as *mut c_void) })?;
                self.host = None;
                self.alias = 0;
                self.shared = None;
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
pub(crate) use mapped_enabled::MappedOwner;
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
    pub(crate) fn new(_: usize, _: bool) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read(&self, _: usize, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
