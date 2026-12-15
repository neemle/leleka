use crate::{Error, Result};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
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
                // SAFETY: self.0 is the non-null handle returned by this type's own dlopen; it is closed exactly once,
                // here.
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
            // SAFETY: the handle is a live dlopen handle and the symbol name is a NUL-terminated literal; null is
            // rejected right below.
            let p = unsafe { libc::dlsym($l.0, $s.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($s.to_str().expect("fixed ABI")));
            }
            // SAFETY: p is the non-null address of the named libcuda export and the target type is that export's C
            // signature (a plain pointer-sized fn pointer on 64-bit Linux, the only target this module is compiled
            // for).
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    fn open_cuda() -> Result<Library> {
        // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and
        // null-checked next.
        let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
        if library.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        Ok(library)
    }
    fn host_alloc(alloc: Alloc, bytes: usize) -> Result<*mut c_void> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid out-pointer, nonzero size, flags 3 = PORTABLE|DEVICEMAP; the pointer is null-checked below.
        // The block is owned by this type and released only by an explicit close() (Drop deliberately leaks instead
        // of freeing).
        check("cuMemHostAlloc", unsafe { alloc(&mut ptr, bytes, 3) })?;
        if ptr.is_null() {
            return Err(Error::InvalidDriverValue("cuMemHostAlloc"));
        }
        Ok(ptr)
    }
    pub(crate) struct MappedOwner {
        library: Option<Library>,
        host: Option<usize>,
        alias: u64,
        free: Option<Free>,
        bytes: usize,
        shared: Option<Rc<RefCell<Records>>>,
    }
    impl MappedOwner {
        pub(crate) fn new(max_t: usize) -> Result<Self> {
            if !(1..=8).contains(&max_t) {
                return Err(Error::InvalidQwenShape);
            }
            let bytes = max_t * 29 * 4;
            let library = open_cuda()?;
            let alloc = sym!(library, c"cuMemHostAlloc", Alloc);
            let address = sym!(library, c"cuMemHostGetDevicePointer_v2", Address);
            let free = sym!(library, c"cuMemFreeHost", Free);
            let ptr = host_alloc(alloc, bytes)?;
            let mut owner = Self {
                library: Some(library),
                host: Some(ptr as usize),
                alias: 0,
                free: Some(free),
                bytes,
                shared: None,
            };
            owner.map_and_zero(address, ptr)?;
            Ok(owner)
        }
        fn map_and_zero(&mut self, address: Address, ptr: *mut c_void) -> Result<()> {
            // SAFETY: `ptr` is the live cuMemHostAlloc block just allocated; the out-pointer is a valid u64 and flags
            // are 0.
            let op = check("cuMemHostGetDevicePointer_v2", unsafe { address(&mut self.alias, ptr, 0) });
            if let Err(primary) = op {
                let _ = self.close();
                return Err(primary);
            }
            if self.alias == 0 || !self.alias.is_multiple_of(256) || self.host.is_none_or(|p| p % 256 != 0) {
                let _ = self.close();
                return Err(Error::InvalidDriverValue("mapped-host-alignment"));
            }
            // SAFETY: `ptr` is the whole freshly allocated block of `bytes` bytes and no GPU work references it yet;
            // zeroing makes the block fully initialized before the first CPU read.
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, self.bytes);
            } // initialized final whole owner; never resized.
            Ok(())
        }
        pub(crate) fn original(max_t: usize, shared: Rc<RefCell<Records>>) -> Self {
            let bytes = max_t * 29 * 4;
            Self { library: None, host: None, alias: 0, free: None, bytes, shared: Some(shared) }
        }
        pub(crate) fn address(&self, offset: usize, n: usize) -> Result<u64> {
            if let Some(shared) = &self.shared {
                return shared.borrow().address(offset, n);
            }
            self.range(offset, n)?;
            self.alias.checked_add(offset as u64).ok_or(Error::InvalidSize)
        }
        fn range(&self, o: usize, n: usize) -> Result<usize> {
            if let Some(shared) = &self.shared {
                return shared.borrow().range(o, n);
            }
            let p = self.host.ok_or(Error::ContextPoisoned)?;
            if n == 0 || o.checked_add(n).is_none_or(|e| e > self.bytes) {
                return Err(Error::InvalidSize);
            }
            p.checked_add(o).ok_or(Error::InvalidSize)
        }
        pub(crate) fn write(&mut self, o: usize, b: &[u8]) -> Result<()> {
            let p = self.range(o, b.len())?;
            // SAFETY: range() delegates to the shared Records, which proved [p, p+len) lies inside the full owner's
            // allocation; that block cannot be freed while this view's Rc is alive (full MappedOwner::close refuses at
            // strong_count > 1) and `b` is a distinct Rust slice. Caller obligation: no enqueued GPU work reads or
            // writes this range.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), p as *mut u8, b.len());
            }
            Ok(())
        }
        pub(crate) fn close(&mut self) -> Result<()> {
            if let Some(p) = self.host {
                // SAFETY: `p` is the block allocated by this owner, still marked owned (host is Some) and freed once;
                // callers drained every stream that references it before close(). On failure host stays Some so Drop
                // leaks the block rather than re-freeing.
                check("cuMemFreeHost", unsafe { (self.free.ok_or(Error::ContextPoisoned)?)(p as *mut c_void) })?;
                self.host = None;
                self.alias = 0;
            }
            self.shared = None;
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
    // Model-free audit tests: a plain 256-aligned Rust block stands in for the cuMemHostAlloc block and a counting
    // function for cuMemFreeHost, so the bounds / free-once / never-free-on-Drop invariants run without a GPU.
    #[cfg(test)]
    mod tests {
        use super::*;
        use std::alloc::{Layout, alloc_zeroed, dealloc};
        use std::sync::Mutex;
        static FREED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        extern "C" fn fake_free(p: *mut c_void) -> i32 {
            FREED.lock().unwrap().push(p as usize);
            0
        }
        fn frees(p: usize) -> usize {
            FREED.lock().unwrap().iter().filter(|q| **q == p).count()
        }
        struct Block(*mut u8, Layout);
        impl Block {
            fn new(total: usize) -> Self {
                let layout = Layout::from_size_align(total, 256).unwrap();
                // SAFETY: nonzero size and a valid layout; null is rejected below.
                let p = unsafe { alloc_zeroed(layout) };
                assert!(!p.is_null());
                FREED.lock().unwrap().retain(|q| *q != p as usize);
                Self(p, layout)
            }
            fn addr(&self) -> usize {
                self.0 as usize
            }
            #[allow(dead_code)]
            fn byte(&self, i: usize) -> u8 {
                // SAFETY: tests only pass i < the block's total size.
                unsafe { *self.0.add(i) }
            }
        }
        impl Drop for Block {
            fn drop(&mut self) {
                // SAFETY: allocated in `new` with exactly this layout and freed once.
                unsafe { dealloc(self.0, self.1) }
            }
        }
        const BYTES: usize = 1024;
        fn owner(b: &Block) -> MappedOwner {
            MappedOwner {
                library: None,
                host: Some(b.addr()),
                alias: b.addr() as u64,
                free: Some(fake_free),
                bytes: BYTES,
                shared: None,
            }
        }
        #[test]
        fn mapped_audit_scalar_owner_bounds_and_free_once() {
            let b = Block::new(BYTES + 256);
            let mut o = owner(&b);
            o.write(BYTES - 4, &[1, 2, 3, 4]).unwrap();
            assert_eq!(b.byte(BYTES - 1), 4);
            assert_eq!(o.write(BYTES - 3, &[1, 2, 3, 4]), Err(Error::InvalidSize));
            assert_eq!(o.write(usize::MAX - 1, &[1, 2, 3, 4]), Err(Error::InvalidSize));
            assert_eq!(b.byte(BYTES), 0);
            assert_eq!(o.close(), Ok(()));
            assert_eq!(o.close(), Ok(()));
            assert_eq!(frees(b.addr()), 1);
        }
        #[test]
        fn mapped_audit_scalar_view_writes_through_the_shared_records_and_never_frees() {
            let b = Block::new(BYTES + 256);
            let records = Rc::new(RefCell::new(Records::borrowed(b.addr(), b.addr() as u64, BYTES).unwrap()));
            let mut view = MappedOwner::original(2, Rc::clone(&records));
            view.write(8, &[1, 2, 3, 4]).unwrap();
            assert_eq!(b.byte(9), 2);
            assert_eq!(view.address(16, 4), Ok(b.addr() as u64 + 16));
            assert_eq!(view.write(BYTES, &[9]), Err(Error::InvalidSize), "bounded by the shared whole-owner Records");
            assert_eq!(b.byte(BYTES), 0);
            assert_eq!(Rc::strong_count(&records), 2);
            assert_eq!(view.close(), Ok(()));
            assert_eq!(Rc::strong_count(&records), 1, "closing the view releases its claim on the owner");
            assert_eq!(frees(b.addr()), 0, "a view never frees the owner's block");
        }
    }
}
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use mapped_enabled::MappedOwner;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct MappedOwner;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl MappedOwner {
    pub(crate) fn new(_: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
