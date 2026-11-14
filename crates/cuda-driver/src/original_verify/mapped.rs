//! Private fixed mapped-host allocation. Caller holds actual Context and drains before CPU access/free.
use crate::{Error, Result};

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
            let p = unsafe { libc::dlsym($l.0, $s.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($s.to_str().expect("fixed ABI")));
            }
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    /// The three mapped buffers of one verify group read by the CPU pool: activations, routed expert ids and route
    /// weights; they are borrowed together because they are published by the same doorbell.
    #[derive(Clone, Copy)]
    pub(crate) struct MappedRouteOperands<'a> {
        pub(crate) activation: &'a MappedAllocation,
        pub(crate) ids: &'a MappedAllocation,
        pub(crate) weights: &'a MappedAllocation,
    }
    /// The rows `first..first + rows` of a group and the widths of one row (hidden size and routed experts per
    /// row) that `with_cpu_rows` maps to slices.
    #[derive(Clone, Copy)]
    pub(crate) struct RouteRowSpan {
        pub(crate) first: usize,
        pub(crate) rows: usize,
        pub(crate) hidden_width: usize,
        pub(crate) top_k: usize,
    }
    /// Every value finite (no infinity, no NaN): the same predicate as `!any(|v| !v.is_finite())`, written as a
    /// branch-free fold over the exponent bits so it vectorizes (the per-element early exit of `any` does not); it
    /// runs over a whole verify group's CPU output (rows x top-10 x hidden floats) once per layer on the decode
    /// critical path. `LELEKA_SINK_SCAN=legacy` (A/B arm) keeps the element-wise `any` scan.
    pub(crate) fn all_finite(rows: &[f32]) -> bool {
        static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *LEGACY.get_or_init(|| crate::settings::var("LELEKA_SINK_SCAN").as_deref() == Ok("legacy")) {
            return !rows.iter().any(|v| !v.is_finite());
        }
        let mut bad = 0u32;
        for chunk in rows.chunks(256) {
            let mut m = 0u32;
            for v in chunk {
                m |= u32::from(v.to_bits() & 0x7f80_0000 == 0x7f80_0000);
            }
            bad |= m;
        }
        bad == 0
    }
    #[cfg(test)]
    #[test]
    fn all_finite_is_the_is_finite_predicate() {
        for len in [0usize, 1, 7, 255, 256, 257, 1000] {
            for at in [0usize, len / 2, len.saturating_sub(1)] {
                for s in finite_specials() {
                    check_all_finite(len, at, s);
                }
            }
        }
    }
    #[cfg(test)]
    fn finite_specials() -> [f32; 13] {
        [
            0.0f32,
            -0.0,
            1.0,
            -3.0e38,
            f32::MAX,
            f32::MIN_POSITIVE,
            1e-45,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffc0_0000),
        ]
    }
    #[cfg(test)]
    fn check_all_finite(len: usize, at: usize, s: f32) {
        let mut v = vec![0.5f32; len];
        if len > 0 {
            v[at] = s;
        }
        assert_eq!(all_finite(&v), !v.iter().any(|x| !x.is_finite()), "len {len} at {at} value {:#x}", s.to_bits());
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
            let library = Library(unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) });
            if library.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let alloc = sym!(library, c"cuMemHostAlloc", Alloc);
            let address = sym!(library, c"cuMemHostGetDevicePointer_v2", Address);
            let free = sym!(library, c"cuMemFreeHost", Free);
            let mut ptr = std::ptr::null_mut();
            check("cuMemHostAlloc", unsafe { alloc(&mut ptr, bytes, 2) })?;
            if ptr.is_null() {
                return Err(Error::InvalidDriverValue("cuMemHostAlloc"));
            }
            let mut owner = Self { library: Some(library), host: Some(ptr as usize), alias: 0, bytes, free };
            let op = check("cuMemHostGetDevicePointer_v2", unsafe { address(&mut owner.alias, ptr, 0) });
            if let Err(primary) = op {
                let _ = owner.close();
                return Err(primary);
            }
            if owner.alias == 0 || owner.alias % 256 != 0 || owner.host.is_none_or(|p| p % 256 != 0) {
                let _ = owner.close();
                return Err(Error::InvalidDriverValue("mapped-host-alignment"));
            }
            // Initialization is performed only after this actual owner is retained;
            // Verifier mapped() uses the same full host memset before publication.
            Ok(owner)
        }
        pub(crate) fn initialize_zero(&mut self) -> Result<()> {
            let p = self.range(0, self.bytes)?;
            unsafe { std::ptr::write_bytes(p as *mut u8, 0, self.bytes) };
            Ok(())
        }
        pub(crate) fn address(&self, offset: usize, n: usize) -> Result<u64> {
            self.range(offset, n)?;
            self.alias.checked_add(offset as u64).ok_or(Error::InvalidSize)
        }
        /// Host-side address of a fixed mapped range, for the thread-safe live
        /// release/diagnostic registry. The owner deregisters before `close`.
        pub(crate) fn host_address(&self, offset: usize, n: usize) -> Result<usize> {
            self.range(offset, n)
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

        pub(crate) fn read_u32(&self, offset: usize) -> Result<u32> {
            let p = self.range(offset, 4)?;
            if p % 4 != 0 {
                return Err(Error::InvalidSize);
            }
            Ok(unsafe { std::ptr::read_volatile(p as *const u32) })
        }
        pub(crate) fn publish_u32(&mut self, offset: usize, value: u32) -> Result<()> {
            let p = self.range(offset, 4)?;
            if p % 4 != 0 {
                return Err(Error::InvalidSize);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            unsafe { std::ptr::write_volatile(p as *mut u32, value) };
            Ok(())
        }
        pub(crate) fn raise_u32(&mut self, offset: usize, value: u32) -> Result<()> {
            let p = self.range(offset, 4)?;
            if p % 4 != 0 {
                return Err(Error::InvalidSize);
            }
            let atomic = unsafe { &*(p as *const std::sync::atomic::AtomicU32) };
            atomic.fetch_max(value, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        pub(crate) fn with_cpu_rows<R>(
            operands: MappedRouteOperands<'_>,
            span: RouteRowSpan,
            consume: impl FnOnce(&[f32], &[i32], &[f32]) -> Result<R>,
        ) -> Result<R> {
            let MappedRouteOperands { activation, ids, weights } = operands;
            let RouteRowSpan { first, rows, hidden_width: n, top_k: k } = span;
            let x = activation.rows_range(first, rows, n)?;
            let i = ids.rows_range(first, rows, k)?;
            let w = weights.rows_range(first, rows, k)?;
            if x % 4 != 0 || i % 4 != 0 || w % 4 != 0 {
                return Err(Error::InvalidSize);
            }
            // The real doorbell seq was observed first. The captured GPU cannot
            // overwrite this group's mapped rows until its actual host flags.
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            consume(
                unsafe { std::slice::from_raw_parts(x as *const f32, rows * n) },
                unsafe { std::slice::from_raw_parts(i as *const i32, rows * k) },
                unsafe { std::slice::from_raw_parts(w as *const f32, rows * k) },
            )
        }
        /// The address of `rows` rows of `width` f32 words starting at row `first`, bounds checked.
        fn rows_range(&self, first: usize, rows: usize, width: usize) -> Result<usize> {
            self.range(
                first.checked_mul(width).and_then(|x| x.checked_mul(4)).ok_or(Error::InvalidSize)?,
                rows.checked_mul(width).and_then(|x| x.checked_mul(4)).ok_or(Error::InvalidSize)?,
            )
        }
        pub(crate) fn with_cpu_output<R>(
            &mut self,
            offset: usize,
            count: usize,
            produce: impl FnOnce(&mut [f32]) -> Result<R>,
        ) -> Result<R> {
            let p = self.range(offset, count.checked_mul(4).ok_or(Error::InvalidSize)?)?;
            if p % 4 != 0 {
                return Err(Error::InvalidSize);
            }
            // Only the controller's just-observed group doorbell can construct
            // this borrow. GPU miss consumers still wait for its unpublished M.
            let rows = unsafe { std::slice::from_raw_parts_mut(p as *mut f32, count) };
            let result = produce(rows)?;
            if !all_finite(rows) {
                return Err(Error::NonFiniteMmqOutput("Original Verifier CPU misses"));
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            Ok(result)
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
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use enabled::{MappedAllocation, MappedRouteOperands, RouteRowSpan};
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
    pub(crate) fn new(_bytes: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn address(&self, _: usize, _: usize) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn write(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn host_address(&self, _: usize, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn read_u32(&self, _: usize) -> Result<u32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn publish_u32(&mut self, _: usize, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn raise_u32(&mut self, _: usize, _: u32) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
