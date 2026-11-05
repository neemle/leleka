//! Moved out of the parent module by STRA-338: fn check, impl Drop_for_Api, impl Api.

#[allow(unused_imports)]
use super::*;

pub(super) fn check(n: &'static str, c: i32) -> Result<()> {
    if c == 0 {
        Ok(())
    } else {
        Err(Error::Driver {
            operation: n,
            code: c,
        })
    }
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
        source: super::super::BufferHandle,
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
