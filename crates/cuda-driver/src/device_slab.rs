//! Slab suballocation of model-lifetime device buffers.
//!
//! The driver rounds every `cuMemAlloc` above 1 MiB up to a multiple of 2 MiB (probe:
//! `scripts/dev/alloc-granularity-probe.py`; the 5090 load ledger agrees: a 322.1 MiB table takes 324 MiB). The dense
//! weights are about 700 separate buffers of 0.5-10 MiB, so the dense-weights stage of the load ledger shows 4,578
//! MiB taken for 3,890 MiB requested: 688 MiB that no kernel reads. A [`SlabAllocator`] packs such buffers, in
//! arrival order and first fit, into 64 MiB slabs (a multiple of the granule: no rounding of its own) and hands out
//! [`DeviceSlice`]s: ordinary `&DeviceBuffer`s (they `Deref` to one) that alias a sub-range, never free it and keep
//! their slab alive. The bytes, their order inside a buffer and every kernel's arithmetic are unchanged; only the
//! address of the buffer moves, 512-byte aligned (cuMemAlloc guarantees 256).
//!
//! Buffers above `direct_above` keep their own allocation (rounding waste of at most 2 MiB on 16 MiB or more is below
//! 12 % and a slab cannot hold them without stranding its tail).
use crate::{Context, DeviceBuffer, Error, Result};
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

/// How [`SlabAllocator`] packs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabPolicy {
    /// Bytes of one slab (a multiple of 2 MiB).
    pub slab_bytes: usize,
    /// A request above this many bytes gets its own allocation.
    pub direct_above: usize,
    /// Alignment of every carved range (a power of two, at least 256).
    pub align: usize,
}

impl SlabPolicy {
    /// The dense weights: 64 MiB slabs, 512-byte alignment, own allocation above 16 MiB.
    pub const DENSE: Self = Self { slab_bytes: 64 << 20, direct_above: 16 << 20, align: 512 };

    pub fn validate(&self) -> Result<()> {
        if self.slab_bytes == 0
            || !self.slab_bytes.is_multiple_of(2 << 20)
            || !self.align.is_power_of_two()
            || self.align < 256
            || self.direct_above == 0
            || self.direct_above > self.slab_bytes
        {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
}

/// Where a request goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    /// The range `[offset, offset + bytes)` of slab `slab`.
    Slab { slab: usize, offset: usize },
    /// A new slab (number `slab`, the next free index) whose first range this is, at offset 0.
    NewSlab { slab: usize },
    /// Its own allocation.
    Direct,
}

/// The first-fit placement, free of the device so that tests can drive it.
#[derive(Debug)]
pub(crate) struct Packer {
    policy: SlabPolicy,
    used: Vec<usize>,
}

impl Packer {
    pub(crate) fn new(policy: SlabPolicy) -> Result<Self> {
        policy.validate()?;
        Ok(Self { policy, used: Vec::new() })
    }

    pub(crate) fn place(&mut self, bytes: usize) -> Result<Placement> {
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        if bytes > self.policy.direct_above {
            return Ok(Placement::Direct);
        }
        let align = self.policy.align;
        let span = bytes.checked_next_multiple_of(align).ok_or(Error::InvalidSize)?;
        for (slab, used) in self.used.iter_mut().enumerate() {
            // `used` is always a multiple of `align`
            if used.checked_add(span).is_some_and(|end| end <= self.policy.slab_bytes) {
                let offset = *used;
                *used += span;
                return Ok(Placement::Slab { slab, offset });
            }
        }
        self.used.push(span);
        Ok(Placement::NewSlab { slab: self.used.len() - 1 })
    }

    /// Bytes handed out (with alignment padding) and the slab count.
    #[cfg(test)]
    pub(crate) fn totals(&self) -> (usize, usize) {
        (self.used.iter().sum(), self.used.len())
    }
}

/// What a [`SlabAllocator`] has done so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabStats {
    pub slabs: usize,
    pub slab_bytes: usize,
    pub carved: usize,
    pub carved_bytes: usize,
    pub direct: usize,
    pub direct_bytes: usize,
}

impl SlabStats {
    /// Device bytes taken: the slabs plus the estimated driver size of the direct allocations.
    pub fn device_bytes_estimate(&self) -> usize {
        self.slab_bytes + self.direct_bytes
    }
}

/// A device buffer of a [`SlabAllocator`]: its own allocation or a sub-range of a shared slab. It `Deref`s to the
/// [`DeviceBuffer`] every kernel entry point takes.
pub struct DeviceSlice<'ctx> {
    backing: SliceBacking<'ctx>,
}

enum SliceBacking<'ctx> {
    Own(DeviceBuffer<'ctx>),
    /// `view` is a borrowed alias of a range of `slab` (dropping it frees nothing); `slab` keeps the memory alive.
    Carved {
        slab: Rc<DeviceBuffer<'ctx>>,
        view: DeviceBuffer<'ctx>,
    },
}

impl<'ctx> DeviceSlice<'ctx> {
    pub fn is_carved(&self) -> bool {
        matches!(self.backing, SliceBacking::Carved { .. })
    }

    /// The buffer this slice dereferences to and, for a carved range, the slab that keeps it alive
    /// (`DeviceRef::from_slice`).
    pub(crate) fn into_parts(self) -> (DeviceBuffer<'ctx>, Option<Rc<DeviceBuffer<'ctx>>>) {
        match self.backing {
            SliceBacking::Own(buffer) => (buffer, None),
            SliceBacking::Carved { slab, view } => (view, Some(slab)),
        }
    }

    /// Release the buffer. The last slice of a slab frees the slab; an error of that free is returned.
    pub fn release(self) -> Result<()> {
        match self.backing {
            SliceBacking::Own(buffer) => buffer.release(),
            SliceBacking::Carved { slab, view } => {
                drop(view);
                match Rc::try_unwrap(slab) {
                    Ok(slab) => slab.release(),
                    Err(_) => Ok(()),
                }
            }
        }
    }
}

impl<'ctx> Deref for DeviceSlice<'ctx> {
    type Target = DeviceBuffer<'ctx>;
    fn deref(&self) -> &DeviceBuffer<'ctx> {
        match &self.backing {
            SliceBacking::Own(buffer) => buffer,
            SliceBacking::Carved { view, .. } => view,
        }
    }
}

impl DerefMut for DeviceSlice<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.backing {
            SliceBacking::Own(buffer) => buffer,
            SliceBacking::Carved { view, .. } => view,
        }
    }
}

/// Packs model-lifetime buffers into shared slabs; see the module comment.
pub struct SlabAllocator<'ctx> {
    context: &'ctx Context<'ctx>,
    packer: Packer,
    slabs: Vec<Rc<DeviceBuffer<'ctx>>>,
    stats: SlabStats,
}

impl<'ctx> SlabAllocator<'ctx> {
    pub fn new(context: &'ctx Context<'ctx>, policy: SlabPolicy) -> Result<Self> {
        Ok(Self { context, packer: Packer::new(policy)?, slabs: Vec::new(), stats: SlabStats::default() })
    }

    pub fn stats(&self) -> SlabStats {
        self.stats
    }

    /// Free the slabs no slice still uses (release every slice first); the first error is returned. A slab that a
    /// slice still shares is freed when its last slice is released or dropped.
    pub fn release(self) -> Result<()> {
        let mut first = None;
        for slab in self.slabs {
            if let Ok(slab) = Rc::try_unwrap(slab)
                && let Err(error) = slab.release()
            {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// A buffer of exactly `bytes` bytes (a view reports `len() == bytes`).
    pub fn allocate(&mut self, bytes: usize) -> Result<DeviceSlice<'ctx>> {
        let placement = self.packer.place(bytes)?;
        match placement {
            Placement::Direct => {
                let buffer = self.context.allocate(bytes)?;
                self.stats.direct += 1;
                self.stats.direct_bytes += crate::vram_ledger::driver_bytes(bytes);
                Ok(DeviceSlice { backing: SliceBacking::Own(buffer) })
            }
            Placement::NewSlab { slab } => {
                let buffer = match self.context.allocate(self.packer.policy.slab_bytes) {
                    Ok(buffer) => buffer,
                    Err(error) => {
                        // the packer already counted the request; take it back so a retry sees the true state
                        self.packer.used.pop();
                        return Err(error);
                    }
                };
                debug_assert_eq!(slab, self.slabs.len());
                self.slabs.push(Rc::new(buffer));
                self.stats.slabs += 1;
                self.stats.slab_bytes += self.packer.policy.slab_bytes;
                self.carve(slab, 0, bytes)
            }
            Placement::Slab { slab, offset } => self.carve(slab, offset, bytes),
        }
    }

    fn carve(&mut self, slab: usize, offset: usize, bytes: usize) -> Result<DeviceSlice<'ctx>> {
        let owner = self.slabs.get(slab).ok_or(Error::InvalidSize)?;
        let view = owner.view(offset, bytes)?;
        self.stats.carved += 1;
        self.stats.carved_bytes += bytes;
        Ok(DeviceSlice { backing: SliceBacking::Carved { slab: Rc::clone(owner), view } })
    }
}

impl<'ctx> DeviceBuffer<'ctx> {
    /// A non-owning buffer aliasing `[offset, offset + len)` of this one (dropping it frees nothing). The caller
    /// keeps `self` alive for as long as the alias is used: [`DeviceSlice`] holds the slab for it.
    pub(crate) fn view(&self, offset: usize, len: usize) -> Result<DeviceBuffer<'ctx>> {
        let handle = self.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(self.bytes, offset, len)?;
        Ok(DeviceBuffer {
            context: self.context,
            handle: Some(handle),
            bytes: len,
            _thread: std::marker::PhantomData,
            borrowed: true,
        })
    }
}

#[cfg(test)]
mod tests;
