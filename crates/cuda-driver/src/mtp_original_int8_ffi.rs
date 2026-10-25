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
    any(target_os = "linux", target_os = "windows"),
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
                // SAFETY: self.0 is the non-null handle returned by this type's own dlopen; it is closed exactly once, here.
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
            // SAFETY: the handle is a live dlopen handle and the symbol name is a NUL-terminated literal; null is rejected right below.
            let p = unsafe { libc::dlsym($l.0, $n.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($n.to_str().expect("static ABI")));
            }
            // SAFETY: p is the non-null address of the named libcuda export and the target type is that export's C signature
            // (a plain pointer-sized fn pointer on 64-bit Linux, the only target this module is compiled for).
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
            // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and null-checked next.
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
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuCtxGetDevice", unsafe { dev(&mut device) })?;
            let mut major = 0;
            let mut shared = 0;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuDeviceGetAttribute", unsafe {
                attr(&mut major, 75, device)
            })?;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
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
                // SAFETY: arch_ptx::image yields the 'static, NUL-terminated PTX (NUL checked at entry; sm86 companions come from
                // sealed_ptx::pinned which re-checks it); `m` is a valid out-pointer and the driver is done with the image on return.
                check("cuModuleLoadData", unsafe {
                    load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
                })?;
                if m.is_null() {
                    return Err(Error::InvalidDriverValue("cuModuleLoadData"));
                }
                owner.module = Some(m as usize);
                for n in entries {
                    let mut f = std::ptr::null_mut();
                    // SAFETY: the module handle was loaded just above and is still owned by `owner`; the entry name is a 'static
                    // NUL-terminated literal; the function out-pointer is valid.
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
            // SAFETY: the function belongs to the module this owner still holds (unloaded only by close_inner/Drop); `stream` is a
            // handle of a live stream owner that is synchronized before it is destroyed; every pointer in `pointers` was rebuilt
            // just above to point into the boxed, never-resized argument storage with the size/type the kernel's .param declares;
            // the driver copies the parameter bytes during this call (also under stream capture), so the storage need not
            // outlive it. Argument/PTX parameter agreement is a producer contract checked by the GPU parity tests, not here.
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
            // SAFETY: dst/src are device or mapped-host (UVA) addresses the producer derived from whole owners with checked extents
            // (checked_subspan / MappedOwner::address); n > 0 and the stream is non-zero. The copy is asynchronous: both owners
            // must outlive the stream drain (graph resources / Context::synchronize on every close path).
            check("cuMemcpyAsync", unsafe {
                (self.copy)(dst, src, n, stream as *mut c_void)
            })
        }
        pub(crate) fn close(mut self) -> Result<()> {
            self.close_inner()
        }
        fn close_inner(&mut self) -> Result<()> {
            if let Some(m) = self.module.take() {
                // SAFETY: the handle was loaded by this owner and is taken (Option::take) so it is unloaded at most once; on failure the
                // library is forgotten so the stored fn pointers stay valid. Callers drain the stream first; unload is not a fence.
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
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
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
    any(target_os = "linux", target_os = "windows"),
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
                // SAFETY: self.0 is the non-null handle returned by this type's own dlopen; it is closed exactly once, here.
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
            // SAFETY: the handle is a live dlopen handle and the symbol name is a NUL-terminated literal; null is rejected right below.
            let p = unsafe { libc::dlsym($l.0, $s.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($s.to_str().expect("fixed ABI")));
            }
            // SAFETY: p is the non-null address of the named libcuda export and the target type is that export's C signature
            // (a plain pointer-sized fn pointer on 64-bit Linux, the only target this module is compiled for).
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
            // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and null-checked next.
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
            // SAFETY: valid out-pointer, nonzero size, flags 3 = PORTABLE|DEVICEMAP; the pointer is null-checked below. The block is
            // owned by this type and released only by an explicit close() (Drop deliberately leaks instead of freeing).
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
            // SAFETY: `ptr` is the live cuMemHostAlloc block just allocated; the out-pointer is a valid u64 and flags are 0.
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
            // SAFETY: `ptr` is the whole freshly allocated block of `bytes` bytes and no GPU work references it yet; zeroing makes
            // the block fully initialized before the first CPU read.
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
            // SAFETY: destination/bytes are a caller-validated whole device span; the memset is enqueued on the legacy default
            // stream and the caller drains (Context::synchronize) before the span is read or freed.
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
            // SAFETY: range() proved [p, p+len) lies inside the live allocation (host is Some, offset+len <= bytes, checked_add) and
            // `b` is a distinct Rust slice, so the ranges cannot overlap. The address is kept as usize on purpose: no Rust reference
            // ever aliases memory the GPU may write. Caller obligation: no enqueued GPU work reads or writes this range.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), p as *mut u8, b.len());
            }
            Ok(())
        }
        /// CPU access only after the real producer stream drained.
        pub(crate) fn read_into(&self, o: usize, b: &mut [u8]) -> Result<()> {
            let p = self.range(o, b.len())?;
            // SAFETY: range() proved [p, p+len) lies inside the live allocation and `b` is a distinct Rust slice. CPU reads happen only
            // after the producing stream was drained (documented at each call site); GPU-written bytes are plain integers.
            unsafe {
                std::ptr::copy_nonoverlapping(p as *const u8, b.as_mut_ptr(), b.len());
            }
            Ok(())
        }
        pub(crate) fn close(&mut self) -> Result<()> {
            if let Some(p) = self.host {
                // SAFETY: `p` is the block allocated by this owner, still marked owned (host is Some) and freed once; callers drained every
                // stream that references it before close(). On failure host stays Some so Drop leaks the block rather than re-freeing.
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
            MappedOwner {
                library: None,
                host: Some(b.addr()),
                alias: b.addr() as u64,
                free: fake_free,
                bytes: BYTES,
            }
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
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use host_enabled::MappedOwner;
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
