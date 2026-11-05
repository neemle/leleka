//! Moved out of the parent module by STRA-338: impl Arena, impl Copy, fn warm, fn copy_parts_record, fn copy_parts_to, fn worker_stack_bytes ....

#[allow(unused_imports)]
use super::*;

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
    pub(super) fn lock_offset(&self) -> usize {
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
