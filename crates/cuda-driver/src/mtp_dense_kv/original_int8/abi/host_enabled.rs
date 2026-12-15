//! MappedOwner of the MTP ABI: a host-allocated block mapped to a device address, zeroed on creation, with bounded
//! write, read and state-zero access. Loads the driver library symbols; Drop frees the block and the library.

use super::{Error, HOST_BYTES, Result};
use std::ffi::c_void;
type Alloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
type Address = unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> i32;
type Free = unsafe extern "C" fn(*mut c_void) -> i32;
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
fn host_alloc(alloc: Alloc, bytes: usize) -> Result<*mut c_void> {
    let mut ptr = std::ptr::null_mut();
    // SAFETY: valid out-pointer, nonzero size, flags 3 = PORTABLE|DEVICEMAP; the pointer is null-checked
    // below. The block is owned by this type and released only by an explicit close() (Drop deliberately
    // leaks instead of freeing).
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
        // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and
        // null-checked next.
        let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
        if library.0.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        let alloc = sym!(library, c"cuMemHostAlloc", Alloc);
        let address = sym!(library, c"cuMemHostGetDevicePointer_v2", Address);
        let free = sym!(library, c"cuMemFreeHost", Free);
        let ptr = host_alloc(alloc, bytes)?;
        let mut owner = Self { library: Some(library), host: Some(ptr as usize), alias: 0, free, bytes };
        owner.publish(address, ptr, context)?;
        Ok(owner)
    }
    /// Map the fresh block to its device alias, check its alignment and zero it; a failure closes the owner.
    fn publish(&mut self, address: Address, ptr: *mut c_void, context: Option<&crate::Context<'_>>) -> Result<()> {
        // SAFETY: `ptr` is the live cuMemHostAlloc block just allocated; the out-pointer is a valid u64 and flags
        // are 0.
        let op = check("cuMemHostGetDevicePointer_v2", unsafe { address(&mut self.alias, ptr, 0) });
        if let Err(primary) = op {
            self.close_or_poison(context);
            return Err(primary);
        }
        if self.alias == 0 || !self.alias.is_multiple_of(256) || self.host.is_none_or(|p| p % 256 != 0) {
            self.close_or_poison(context);
            return Err(Error::InvalidDriverValue("mapped-host-alignment"));
        }
        // SAFETY: `ptr` is the whole freshly allocated block of `bytes` bytes and no GPU work references it yet;
        // zeroing makes the block fully initialized before the first CPU read.
        unsafe {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, self.bytes);
        } // initialized final whole owner; never resized.
        Ok(())
    }
    fn close_or_poison(&mut self, context: Option<&crate::Context<'_>>) {
        if self.close().is_err()
            && let Some(c) = context
        {
            c.poison();
            c.retain_driver();
        }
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
        // SAFETY: destination/bytes are a caller-validated whole device span; the memset is enqueued on the
        // legacy default stream and the caller drains (Context::synchronize) before the span is read or freed.
        check("cuMemsetD8Async", unsafe { zero(destination, 0, bytes, std::ptr::null_mut()) })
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
        // SAFETY: range() proved [p, p+len) lies inside the live allocation (host is Some, offset+len <= bytes,
        // checked_add) and `b` is a distinct Rust slice, so the ranges cannot overlap. The address is kept as
        // usize on purpose: no Rust reference ever aliases memory the GPU may write. Caller obligation: no
        // enqueued GPU work reads or writes this range.
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), p as *mut u8, b.len());
        }
        Ok(())
    }
    /// CPU access only after the real producer stream drained.
    pub(crate) fn read_into(&self, o: usize, b: &mut [u8]) -> Result<()> {
        let p = self.range(o, b.len())?;
        // SAFETY: range() proved [p, p+len) lies inside the live allocation and `b` is a distinct Rust slice. CPU
        // reads happen only after the producing stream was drained (documented at each call site); GPU-written
        // bytes are plain integers.
        unsafe {
            std::ptr::copy_nonoverlapping(p as *const u8, b.as_mut_ptr(), b.len());
        }
        Ok(())
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        if let Some(p) = self.host {
            // SAFETY: `p` is the block allocated by this owner, still marked owned (host is Some) and freed once;
            // callers drained every stream that references it before close(). On failure host stays Some so Drop
            // leaks the block rather than re-freeing.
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
    const BYTES: usize = 96;
    fn owner(b: &Block) -> MappedOwner {
        MappedOwner { library: None, host: Some(b.addr()), alias: b.addr() as u64, free: fake_free, bytes: BYTES }
    }
    #[test]
    fn mapped_audit_int8_write_read_into_stay_inside_and_close_frees_once() {
        let b = Block::new(BYTES + 256);
        let mut o = owner(&b);
        o.write(BYTES - 4, &[1, 2, 3, 4]).unwrap();
        let mut out = [0u8; 4];
        o.read_into(BYTES - 4, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4]);
        assert_eq!(o.write(BYTES - 3, &[1, 2, 3, 4]), Err(Error::InvalidSize));
        assert_eq!(o.read_into(BYTES - 3, &mut out), Err(Error::InvalidSize));
        assert_eq!(o.read_into(usize::MAX, &mut out), Err(Error::InvalidSize));
        assert_eq!(o.read_into(0, &mut []), Err(Error::InvalidSize));
        assert_eq!(b.byte(BYTES), 0);
        assert_eq!(o.address(0, BYTES), Ok(b.addr() as u64));
        assert_eq!(o.address(1, BYTES), Err(Error::InvalidSize));
        assert_eq!(o.close(), Ok(()));
        assert_eq!(o.close(), Ok(()));
        assert_eq!(frees(b.addr()), 1);
        assert_eq!(o.read_into(0, &mut out), Err(Error::ContextPoisoned));
    }
    #[test]
    fn mapped_audit_int8_drop_without_close_never_frees() {
        let b = Block::new(BYTES);
        drop(owner(&b));
        assert_eq!(frees(b.addr()), 0);
    }
}
