//! Private fixed mapped-host allocation. Caller holds actual Context and drains before CPU access/free.
use crate::{Error, Result};
use leleka_context::geometry::QsaGeometry;
/// Original payload + four 256 B cursor alignment allowances, for the serving context of `geometry`
/// (`276_825_088` at the trained 262144 cells).
fn configured_bytes(geometry: QsaGeometry) -> Result<usize> {
    geometry.mapped_host_bytes().map_err(|_| Error::InvalidSize)
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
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
                // SAFETY: `self.0` is the one dlopen reference this wrapper owns; it is closed exactly once, here.
                // No function pointer resolved from it is called after the owning `MappedAllocation` is gone (a
                // still-allocated owner `forget`s the Library instead, see `Drop for MappedAllocation`).
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }
    fn check(op: &'static str, n: i32) -> Result<()> {
        if n == 0 { Ok(()) } else { Err(Error::Driver { operation: op, code: n }) }
    }
    macro_rules! sym {
        ($l:ident,$s:literal,$t:ty) => {{
            // SAFETY: `$l.0` is a live dlopen handle and `$s` a NUL-terminated literal.
            let p = unsafe { libc::dlsym($l.0, $s.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($s.to_str().expect("fixed ABI")));
            }
            // SAFETY: `$t` is the exact Linux64 C signature of the named CUDA driver entry point.
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    fn open_library() -> Result<Library> {
        // SAFETY: fixed library name and flags; the returned handle (checked non-null next) is owned by `Library`.
        let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
        if library.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        Ok(library)
    }
    pub(crate) struct MappedAllocation {
        library: Option<Library>,
        host: Option<usize>,
        alias: u64,
        bytes: usize,
        free: Free,
    }
    impl MappedAllocation {
        pub(crate) fn new(geometry: QsaGeometry) -> Result<Self> {
            let library = open_library()?;
            let alloc = sym!(library, c"cuMemHostAlloc", Alloc);
            let address = sym!(library, c"cuMemHostGetDevicePointer_v2", Address);
            let free = sym!(library, c"cuMemFreeHost", Free);
            let bytes = configured_bytes(geometry)?;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: valid out pointer; flags 3 = PORTABLE|DEVICEMAP; a context is current (the caller holds the
            // Context). On success the allocation is `bytes` long, page-aligned, and owned by `MappedAllocation`
            // until `close`.
            check("cuMemHostAlloc", unsafe { alloc(&mut ptr, bytes, 3) })?;
            if ptr.is_null() {
                return Err(Error::InvalidDriverValue("cuMemHostAlloc"));
            }
            let owner = Self { library: Some(library), host: Some(ptr as usize), alias: 0, bytes, free };
            Self::map_and_zero(owner, address, ptr)
        }
        /// Maps the allocation to its device alias (page-aligned both ways) and zeroes it; any failure closes it.
        fn map_and_zero(mut owner: Self, address: Address, ptr: *mut c_void) -> Result<Self> {
            // SAFETY: `ptr` is the base of the live cuMemHostAlloc allocation above (DEVICEMAP), valid out pointer.
            let op = check("cuMemHostGetDevicePointer_v2", unsafe { address(&mut owner.alias, ptr, 0) });
            if let Err(primary) = op {
                let _ = owner.close();
                return Err(primary);
            }
            if owner.alias == 0 || !owner.alias.is_multiple_of(256) || owner.host.is_none_or(|p| p % 256 != 0) {
                let _ = owner.close();
                return Err(Error::InvalidDriverValue("mapped-host-alignment"));
            }
            // SAFETY: `ptr` is the base of the live `bytes`-long host allocation, no other reference to it exists yet
            // and no GPU work has been enqueued; after this the whole allocation is initialized and never resized.
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, owner.bytes);
            }
            Ok(owner)
        }
        pub(crate) fn bytes(&self) -> usize {
            self.bytes
        }
        pub(crate) fn address(&self, offset: usize, n: usize) -> Result<u64> {
            self.range(offset, n)?;
            self.alias.checked_add(offset as u64).ok_or(Error::InvalidSize)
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
            // SAFETY: `range` proved `[p, p + b.len())` lies inside the live allocation (`host` is Some, offset+len <=
            // `bytes`, no wrap) and `&mut self` excludes other CPU access. `b` is a caller slice and cannot overlap the
            // driver allocation. The caller drains the GPU before writing (every public caller synchronizes first:
            // no kernel may read these cells while the CPU writes them).
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), p as *mut u8, b.len());
            }
            Ok(())
        }
        /// Copy `out.len()` bytes of the mapped host image starting at `o` (the prefix-cache export of K/V cells).
        pub(crate) fn read(&self, o: usize, out: &mut [u8]) -> Result<()> {
            let p = self.range(o, out.len())?;
            // SAFETY: `range` proved `[p, p + out.len())` lies inside the live allocation; `out` is a caller slice that
            // cannot overlap it. Reads of cells the GPU wrote are ordered by the caller's prior context synchronize.
            unsafe {
                std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), out.len());
            }
            Ok(())
        }
        /// `read` into bytes that are not initialised yet (the prefix-cache export fills a fresh buffer without
        /// zeroing it first); every byte of `out` is written.
        pub(crate) fn read_uninit(&self, o: usize, out: &mut [std::mem::MaybeUninit<u8>]) -> Result<()> {
            let p = self.range(o, out.len())?;
            // SAFETY: as `read`: `range` proved `[p, p + out.len())` lies inside the live allocation and `out` is a
            // caller slice that cannot overlap it; the copy writes all `out.len()` bytes of `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr().cast::<u8>(), out.len());
            }
            Ok(())
        }
        pub(crate) fn close(&mut self) -> Result<()> {
            if let Some(p) = self.host {
                // SAFETY: `p` is the base returned by cuMemHostAlloc and not yet freed (`host` is cleared only after a
                // successful free). The caller (`QsaPromptKv::close_inner`) frees only after a successful context
                // synchronize, so no copy or kernel still references the allocation; on any doubt it `forget`s it.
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
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use enabled::MappedAllocation;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct MappedAllocation;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl MappedAllocation {
    pub(crate) fn new(_: QsaGeometry) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn bytes(&self) -> usize {
        0
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read(&self, _: usize, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read_uninit(&self, _: usize, _: &mut [std::mem::MaybeUninit<u8>]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
