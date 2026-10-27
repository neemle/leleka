//! Audited Linux FileExpertSource storage boundary. Address records are private;
//! no Context, Rc, CUDA buffer or source certificate is Send.
use crate::{Error, Result};
use std::{
    ffi::{CStr, c_void},
    sync::Arc,
};
type P = *mut c_void;
type Alloc = unsafe extern "C" fn(*mut P, usize, u32) -> i32;
type Free = unsafe extern "C" fn(P) -> i32;
type Register = unsafe extern "C" fn(P, usize, u32) -> i32;
type DtoH = unsafe extern "C" fn(P, u64, usize, P) -> i32;
type Alias = unsafe extern "C" fn(*mut u64, P, u32) -> i32;
fn check(n: &'static str, c: i32) -> Result<()> {
    if c == 0 {
        Ok(())
    } else {
        Err(Error::Driver {
            operation: n,
            code: c,
        })
    }
}
pub(crate) struct Api {
    library: usize,
    alloc: Alloc,
    free: Free,
    register: Register,
    unregister: Free,
    alias: Alias,
    dtoh: DtoH,
}
impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: `library` is the single dlopen reference taken by `load`; the table is shared as `Arc<Api>`, so this runs after its last user.
        unsafe {
            libc::dlclose(self.library as P);
        }
    }
}
impl Api {
    pub(crate) fn load() -> Result<Arc<Self>> {
        let l =
            // SAFETY: fixed NUL-terminated library name and flags.
            unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if l.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        struct Opening(P);
        impl Drop for Opening {
            fn drop(&mut self) {
                // SAFETY: `self.0` is the live handle `dlopen` returned; closed once, only on the early-return paths of `load`.
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
        let opening = Opening(l);
        fn symbol(l: P, n: &'static CStr) -> Result<P> {
            // SAFETY: live dlopen handle and a NUL-terminated static symbol name.
            let p = unsafe { libc::dlsym(l, n.as_ptr()) };
            if p.is_null() {
                Err(Error::MissingSymbol(
                    n.to_str().unwrap_or("FileExpertSource symbol"),
                ))
            } else {
                Ok(p)
            }
        }
        macro_rules! sym {
            ($n:literal,$t:ty) => {
                // SAFETY: non-null address of the named CUDA Driver symbol; every `$t` is that symbol's exact Linux64 C signature.
                unsafe { std::mem::transmute::<P, $t>(symbol(l, $n)?) }
            };
        }
        let api = Arc::new(Self {
            library: l as usize,
            alloc: sym!(c"cuMemHostAlloc", Alloc),
            free: sym!(c"cuMemFreeHost", Free),
            register: sym!(c"cuMemHostRegister_v2", Register),
            unregister: sym!(c"cuMemHostUnregister", Free),
            alias: sym!(c"cuMemHostGetDevicePointer_v2", Alias),
            dtoh: sym!(c"cuMemcpyDtoHAsync_v2", DtoH),
        });
        std::mem::forget(opening);
        Ok(api)
    }
    pub(crate) fn allocate(&self, bytes: usize, pin: bool) -> Result<Arena> {
        if bytes == 0 {
            return Ok(Arena {
                address: 0,
                bytes: 0,
                alias: 0,
                full_pin: false,
                partial: 0,
                locked: 0,
                lock_off: 0,
            });
        }
        if pin {
            let mut p = std::ptr::null_mut();
            // SAFETY: valid out pointer and non-zero size; flags PORTABLE|DEVICEMAP. A zero code with a null pointer is treated as failure.
            if unsafe { (self.alloc)(&mut p, bytes, 3) } == 0 && !p.is_null() {
                let mut alias = 0;
                // SAFETY: `p` is the live allocation just returned; valid out pointer for the device alias.
                if unsafe { (self.alias)(&mut alias, p, 0) } == 0 && alias != 0 {
                    return Ok(Arena {
                        address: p as usize,
                        bytes,
                        alias,
                        full_pin: true,
                        partial: 0,
                        locked: 0,
                        lock_off: 0,
                    });
                }
                // SAFETY: `p` is the base `cuMemHostAlloc` just returned and nothing else saw it; freed once.
                check("cuMemFreeHost", unsafe { (self.free)(p) })?;
            }
        }
        // SAFETY: plain `malloc` of a non-zero size; null is checked. The block is uninitialised: `Arena::part` is only reachable after every byte was written (see its comment).
        let p = unsafe { libc::malloc(bytes) };
        if p.is_null() {
            return Err(Error::HostAllocation);
        }
        Ok(Arena {
            address: p as usize,
            bytes,
            alias: 0,
            full_pin: false,
            partial: 0,
            locked: 0,
            lock_off: 0,
        })
    }
    pub(crate) fn exchange_allocate(&self, bytes: usize) -> Result<Arena> {
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: valid out pointer and non-zero size; flags 0 (plain page-locked, no device mapping).
        if unsafe { (self.alloc)(&mut p, bytes, 0) } == 0 && !p.is_null() {
            return Ok(Arena {
                address: p as usize,
                bytes,
                alias: 0,
                full_pin: true,
                partial: 0,
                locked: 0,
                lock_off: 0,
            });
        }
        // SAFETY: plain `malloc` of a non-zero size; null is checked. Only read (`part`) after a full device write.
        let p = unsafe { libc::malloc(bytes) };
        if p.is_null() {
            return Err(Error::HostAllocation);
        }
        Ok(Arena {
            address: p as usize,
            bytes,
            alias: 0,
            full_pin: false,
            partial: 0,
            locked: 0,
            lock_off: 0,
        })
    }
    pub(crate) fn exchange_copy(
        &self,
        arena: &Arena,
        offset: usize,
        source: super::BufferHandle,
        bytes: usize,
        stream: usize,
    ) -> Result<()> {
        source.validate_extent(bytes)?;
        if bytes == 0
            || offset.checked_add(bytes).is_none_or(|n| n > arena.bytes)
            || arena.address == 0
        {
            return Err(Error::InvalidSize);
        }
        // SAFETY: `offset + bytes <= arena.bytes` (checked above), so the destination is inside the live arena; `source` extent validated.
        // A pinned (`full_pin`) arena is written asynchronously: `stage_swaps` synchronizes the stream before any `part` read and before `close`;
        // a `malloc` arena is pageable, so the driver completes the copy before returning.
        check("cuMemcpyDtoHAsync_v2", unsafe {
            (self.dtoh)(
                (arena.address + offset) as P,
                source.qwen_address(),
                bytes,
                stream as P,
            )
        })
    }
    pub(crate) fn register_prefix(&self, arena: &mut Arena, bytes: usize) -> Result<bool> {
        if arena.full_pin || arena.partial != 0 || bytes == 0 || bytes > arena.bytes {
            return Err(Error::InvalidSize);
        }
        // SAFETY: `arena.address..+bytes` (`bytes <= arena.bytes`) is the live `malloc` block, not resized or freed until `close` unregisters it first.
        if unsafe { (self.register)(arena.address as P, bytes, 3) } != 0 {
            return Ok(false);
        }
        arena.partial = bytes;
        let mut alias = 0;
        // SAFETY: the base was just registered with DEVICEMAP; valid out pointer.
        if unsafe { (self.alias)(&mut alias, arena.address as P, 0) } == 0 && alias != 0 {
            arena.alias = alias;
        } else {
            // SAFETY: identical base that was just registered.
            check("cuMemHostUnregister", unsafe {
                (self.unregister)(arena.address as P)
            })?;
            arena.partial = 0;
        }
        // Original stops after the first accepted registration even if alias fails.
        Ok(true)
    }
    pub(crate) fn close(&self, arena: &mut Arena) -> Result<()> {
        if arena.address == 0 {
            return Ok(());
        }
        if arena.full_pin {
            // SAFETY: base returned by `cuMemHostAlloc` for this `full_pin` arena; `close` frees it once (address zeroed) after `context.synchronize()`.
            check("cuMemFreeHost", unsafe { (self.free)(arena.address as P) })?;
        } else {
            if arena.partial > 0 {
                // SAFETY: identical base that `register_prefix` registered (`partial > 0`); unregistered once, before the block is freed.
                check("cuMemHostUnregister", unsafe {
                    (self.unregister)(arena.address as P)
                })?;
                arena.partial = 0;
            }
            if arena.locked > 0 {
                // SAFETY: the exact range `lock_remainder` mlock'd, still inside the live `malloc` block.
                unsafe {
                    libc::munlock((arena.address + arena.lock_offset()) as P, arena.locked);
                }
            }
            // SAFETY: `malloc`ed base, unregistered above; freed once (address zeroed).
            unsafe {
                libc::free(arena.address as P);
            }
        }
        arena.address = 0;
        arena.alias = 0;
        Ok(())
    }
}
/// Raw allocation is not readable until every retained fill job has joined.
/// No Drop CUDA call without a genuine entered Context; actor closes explicitly.
pub(crate) struct Arena {
    address: usize,
    bytes: usize,
    alias: u64,
    full_pin: bool,
    partial: usize,
    locked: usize,
    lock_off: usize,
}
impl Arena {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    pub(crate) fn pin_limit(&self) -> usize {
        if self.full_pin {
            self.bytes
        } else {
            self.partial
        }
    }
    pub(crate) fn locked(&self) -> usize {
        self.locked
    }
    fn lock_offset(&self) -> usize {
        self.lock_off
    }
    pub(crate) fn lock_remainder(&mut self) {
        self.lock_off = self.partial;
        let n = self.bytes - self.partial;
        // SAFETY: `partial..bytes` lies inside the live `malloc` block; mlock only pins pages, failure is tolerated.
        if n > 0 && unsafe { libc::mlock((self.address + self.partial) as P, n) } == 0 {
            self.locked = n;
        }
    }
    pub(crate) fn write(&self, offset: usize, parts: [&[u8]; 3]) -> Result<Copy> {
        let mut n = 0usize;
        let mut source = [(0, 0); 3];
        for (i, p) in parts.into_iter().enumerate() {
            if p.is_empty() {
                return Err(Error::InvalidSize);
            }
            n = n.checked_add(p.len()).ok_or(Error::InvalidSize)?;
            source[i] = (p.as_ptr() as usize, p.len());
        }
        if offset.checked_add(n).is_none_or(|n| n > self.bytes) {
            return Err(Error::InvalidSize);
        }
        Ok(Copy {
            source,
            destination: self.address.checked_add(offset).ok_or(Error::InvalidSize)?,
            bytes: n,
        })
    }
    pub(crate) fn part(&self, offset: usize, bytes: usize) -> Result<&[u8]> {
        if offset.checked_add(bytes).is_none_or(|n| n > self.bytes) || self.address == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: caller only exposes this after all initialization workers joined.
        // Audit: the block comes from `malloc`/`cuMemHostAlloc` uninitialised. `build_cache_complement` assigns
        // contiguous offsets covering `[0, bytes)` and writes every one before `ready`; the exchange arena is read
        // only for experts `stage_swaps` copied into (after its stream synchronize).
        Ok(unsafe { std::slice::from_raw_parts((self.address + offset) as *const u8, bytes) })
    }
    pub(crate) fn overwrite(&self, offset: usize, source: &[u8]) -> Result<()> {
        if source.is_empty()
            || offset
                .checked_add(source.len())
                .is_none_or(|n| n > self.bytes)
            || self.address == 0
        {
            return Err(Error::InvalidSize);
        }
        let d = self.address.checked_add(offset).ok_or(Error::InvalidSize)?;
        let p = source.as_ptr() as usize;
        if p < d + source.len() && d < p + source.len() {
            return Err(Error::InvalidSize);
        }
        // SAFETY: source actor owns the exclusive mutable complement and all earlier
        // blob loans/DMA consumers have ended before actual cache-completion commit.
        // (`commit_exchanges` takes `&mut self`, so no `OriginalFileSourceBlob` borrowing this arena is alive;
        // `d..d+len` is inside the arena and checked disjoint from `source`.)
        unsafe {
            std::ptr::copy_nonoverlapping(source.as_ptr(), d as *mut u8, source.len());
        }
        Ok(())
    }
    pub(crate) fn alias(&self, offset: usize, bytes: usize) -> Result<Option<u64>> {
        if offset.checked_add(bytes).is_none_or(|n| n > self.bytes) {
            return Err(Error::InvalidSize);
        }
        if self.alias == 0 || offset + bytes > self.pin_limit() {
            return Ok(None);
        }
        self.alias
            .checked_add(offset as u64)
            .map(Some)
            .ok_or(Error::InvalidSize)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Copy {
    source: [(usize, usize); 3],
    destination: usize,
    bytes: usize,
}
impl Copy {
    pub(crate) fn into_slice(parts: [&[u8]; 3], out: &mut [u8]) -> Result<Self> {
        let n = parts.iter().try_fold(0usize, |n, p| {
            n.checked_add(p.len()).ok_or(Error::InvalidSize)
        })?;
        if n > out.len() {
            return Err(Error::InvalidSize);
        }
        Ok(Self {
            source: parts.map(|p| (p.as_ptr() as usize, p.len())),
            destination: out.as_mut_ptr() as usize,
            bytes: n,
        })
    }
    pub(crate) fn run(&self) -> Result<()> {
        let mut at = 0usize;
        for (p, n) in self.source {
            let d = self.destination.checked_add(at).ok_or(Error::InvalidSize)?;
            if p == 0 || n == 0 || p.checked_add(n).is_none_or(|e| p < d + n && d < e) {
                return Err(Error::InvalidSize);
            }
            // SAFETY: `run` checked each source/destination pair for overlap and overflow; the destination is inside the arena/stage (checked by `write`/`into_slice`), sources are retained mapped file bytes. Callers run it before the owners are released.
            unsafe {
                std::ptr::copy_nonoverlapping(p as *const u8, d as *mut u8, n);
            }
            at = at.checked_add(n).ok_or(Error::InvalidSize)?;
        }
        if at != self.bytes {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
}
pub(crate) fn warm(parts: [&[u8]; 3]) {
    for p in parts {
        let first = (p.as_ptr() as usize) & !4095usize;
        let end = (p.as_ptr() as usize).saturating_add(p.len());
        if end > first {
            // SAFETY: `madvise(WILLNEED)` is advice only; a range outside a mapping merely fails with ENOMEM.
            unsafe {
                libc::madvise(first as P, end - first, libc::MADV_WILLNEED);
            }
        }
    }
}

pub(crate) fn copy_parts_record(parts: [(usize, usize); 3], out: &mut [u8]) -> Result<Copy> {
    let n = parts.iter().try_fold(0usize, |n, (_, b)| {
        n.checked_add(*b).ok_or(Error::InvalidSize)
    })?;
    if n > out.len()
        || parts
            .iter()
            .any(|(p, b)| *p == 0 || *b == 0 || p.checked_add(*b).is_none())
    {
        return Err(Error::InvalidSize);
    }
    Ok(Copy {
        source: parts,
        destination: out.as_mut_ptr() as usize,
        bytes: n,
    })
}
pub(crate) fn copy_parts_to(parts: [(usize, usize); 3], out: &mut [u8]) -> Result<()> {
    copy_parts_record(parts, out)?.run()
}
/// Original std::thread's Linux default pthread stack derives from the startup
/// RLIMIT_STACK. Root must preserve this launch limit; no system limit is set.
pub(crate) fn worker_stack_bytes() -> Result<usize> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid pointer to a local `rlimit`.
    if unsafe { libc::getrlimit(libc::RLIMIT_STACK, &mut limit) } != 0
        || limit.rlim_cur == 0
        || limit.rlim_cur == libc::RLIM_INFINITY
    {
        return Err(Error::BudgetExceeded);
    }
    let n = usize::try_from(limit.rlim_cur).map_err(|_| Error::BudgetExceeded)?;
    if n < libc::PTHREAD_STACK_MIN || n > 16 * 1024 * 1024 {
        return Err(Error::BudgetExceeded);
    }
    Ok(n)
}
pub(crate) fn partial_pin_cap(value: Option<&str>) -> usize {
    let v = value.and_then(|v| std::ffi::CString::new(v).ok());
    // Original atof positive-prefix semantics (including whitespace/exponent).
    // SAFETY: `v` is a NUL-terminated `CString`; the end pointer is null.
    let n = v.as_ref().map_or(24.0, |v| unsafe {
        libc::strtod(v.as_ptr(), std::ptr::null_mut())
    });
    let n = if n > 0.0 { n } else { 24.0 };
    (n * 1073741824.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(bytes: usize) -> Arena {
        // SAFETY: zeroed allocation of a non-zero size; released by `release` below.
        let p = unsafe { libc::calloc(1, bytes) };
        assert!(!p.is_null());
        Arena { address: p as usize, bytes, alias: 0, full_pin: false, partial: 0, locked: 0, lock_off: 0 }
    }
    fn release(arena: Arena) {
        // SAFETY: the block `arena` above allocated, freed once.
        unsafe { libc::free(arena.address as P) };
    }

    /// Every raw view of the arena (`write` record, `part`, `overwrite`) is bounded by the allocation.
    #[test]
    fn arena_write_part_and_overwrite_stay_inside_the_block() {
        let a = arena(64);
        let (x, y, z) = ([1u8; 8], [2u8; 8], [3u8; 8]);
        assert!(a.write(41, [&x, &y, &z]).is_err(), "41 + 24 > 64");
        assert!(a.write(usize::MAX - 3, [&x, &y, &z]).is_err(), "offset overflow");
        assert!(a.write(0, [&x, &[], &z]).is_err(), "empty part");
        a.write(40, [&x, &y, &z]).unwrap().run().unwrap();
        assert_eq!(a.part(40, 24).unwrap(), [&x[..], &y, &z].concat());
        assert!(a.part(41, 24).is_err());
        assert!(a.part(usize::MAX, 2).is_err());
        assert!(a.overwrite(61, &[0u8; 4]).is_err());
        assert!(a.overwrite(0, &[]).is_err());
        a.overwrite(60, &[7u8; 4]).unwrap();
        assert_eq!(a.part(60, 4).unwrap(), [7u8; 4]);
        let inside = a.part(0, 8).unwrap();
        assert!(a.overwrite(4, inside).is_err(), "source overlapping the destination");
        release(a);
    }

    /// A `Copy` record is raw addresses; `run` refuses overlap, null/empty pieces and oversize before moving a byte.
    #[test]
    fn copy_records_refuse_overlap_empty_null_and_oversize_parts() {
        let mut out = vec![0u8; 12];
        let base = out.as_ptr() as usize;
        let src = [5u8; 12];
        let at = |i: usize| src[i..].as_ptr() as usize;
        assert!(copy_parts_record([(at(0), 4), (at(4), 4), (at(8), 5)], &mut out).is_err(), "13 > 12");
        assert!(copy_parts_record([(at(0), 4), (0, 4), (at(8), 4)], &mut out).is_err(), "null piece");
        assert!(copy_parts_record([(at(0), 4), (at(4), 0), (at(8), 4)], &mut out).is_err(), "empty piece");
        assert!(copy_parts_record([(at(0), 4), (usize::MAX - 1, 4), (at(8), 4)], &mut out).is_err(), "address overflow");
        assert!(copy_parts_to([(base + 2, 4), (at(4), 4), (at(8), 4)], &mut out).is_err(), "source overlapping the output");
        assert!(out.iter().all(|b| *b == 0));
        copy_parts_to([(at(0), 4), (at(4), 4), (at(8), 4)], &mut out).unwrap();
        assert_eq!(out, src);
    }

    #[test]
    fn partial_pin_cap_parses_a_positive_prefix_and_falls_back_to_24_gib() {
        const GIB: usize = 1 << 30;
        assert_eq!(partial_pin_cap(None), 24 * GIB);
        assert_eq!(partial_pin_cap(Some("")), 24 * GIB);
        assert_eq!(partial_pin_cap(Some("-3")), 24 * GIB);
        assert_eq!(partial_pin_cap(Some("nan")), 24 * GIB);
        assert_eq!(partial_pin_cap(Some("0.5")), GIB / 2);
        assert_eq!(partial_pin_cap(Some(" 2x")), 2 * GIB);
        assert_eq!(partial_pin_cap(Some("1e999")), usize::MAX);
        assert_eq!(partial_pin_cap(Some("1\0")), 24 * GIB, "an interior NUL cannot be passed to strtod");
    }
}
