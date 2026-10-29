//! Slab suballocation of model-lifetime device buffers.
//!
//! The driver rounds every `cuMemAlloc` above 1 MiB up to a multiple of 2 MiB (probe: `scripts/dev/alloc-granularity-probe.py`;
//! the 5090 load ledger agrees: a 322.1 MiB table takes 324 MiB). The dense weights are about 700 separate buffers of
//! 0.5-10 MiB, so the dense-weights stage of the load ledger shows 4,578 MiB taken for 3,890 MiB requested: 688 MiB that no
//! kernel reads. A [`SlabAllocator`] packs such buffers, in arrival order and first fit, into 64 MiB slabs (a multiple of the
//! granule: no rounding of its own) and hands out [`DeviceSlice`]s: ordinary `&DeviceBuffer`s (they `Deref` to one) that
//! alias a sub-range, never free it and keep their slab alive. The bytes, their order inside a buffer and every kernel's
//! arithmetic are unchanged; only the address of the buffer moves, 512-byte aligned (cuMemAlloc guarantees 256).
//!
//! Buffers above `direct_above` keep their own allocation (rounding waste of at most 2 MiB on 16 MiB or more is below 12 %
//! and a slab cannot hold them without stranding its tail).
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
    Carved { slab: Rc<DeviceBuffer<'ctx>>, view: DeviceBuffer<'ctx> },
}

impl<'ctx> DeviceSlice<'ctx> {
    pub fn is_carved(&self) -> bool {
        matches!(self.backing, SliceBacking::Carved { .. })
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
    /// A non-owning buffer aliasing `[offset, offset + len)` of this one (dropping it frees nothing). The caller keeps `self`
    /// alive for as long as the alias is used: [`DeviceSlice`] holds the slab for it.
    pub(crate) fn view(&self, offset: usize, len: usize) -> Result<DeviceBuffer<'ctx>> {
        let handle = self.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(self.bytes, offset, len)?;
        Ok(DeviceBuffer { context: self.context, handle: Some(handle), bytes: len, _thread: std::marker::PhantomData, borrowed: true })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_ledger::driver_bytes;

    const MIB: usize = 1 << 20;

    fn packer() -> Packer {
        Packer::new(SlabPolicy::DENSE).unwrap()
    }

    #[test]
    fn the_policy_refuses_what_the_driver_cannot_honour() {
        assert!(SlabPolicy::DENSE.validate().is_ok());
        for bad in [
            SlabPolicy { slab_bytes: 0, ..SlabPolicy::DENSE },
            SlabPolicy { slab_bytes: 3 * MIB, ..SlabPolicy::DENSE },
            SlabPolicy { align: 100, ..SlabPolicy::DENSE },
            SlabPolicy { align: 128, ..SlabPolicy::DENSE },
            SlabPolicy { direct_above: 0, ..SlabPolicy::DENSE },
            SlabPolicy { direct_above: 128 * MIB, ..SlabPolicy::DENSE },
        ] {
            assert_eq!(bad.validate(), Err(Error::InvalidSize), "{bad:?}");
        }
        assert_eq!(packer().place(0), Err(Error::InvalidSize));
    }

    #[test]
    fn requests_fill_a_slab_in_order_aligned_and_a_full_slab_opens_the_next() {
        let mut p = packer();
        assert_eq!(p.place(100).unwrap(), Placement::NewSlab { slab: 0 });
        assert_eq!(p.place(1000).unwrap(), Placement::Slab { slab: 0, offset: 512 });
        assert_eq!(p.place(512).unwrap(), Placement::Slab { slab: 0, offset: 1536 });
        assert_eq!(p.place(10 * MIB).unwrap(), Placement::Slab { slab: 0, offset: 2048 });
        // 4 x 15 MiB do not fit behind that: the slab holds 64 MiB
        let mut slabs = std::collections::BTreeSet::new();
        for _ in 0..4 {
            match p.place(15 * MIB).unwrap() {
                Placement::Slab { slab, .. } | Placement::NewSlab { slab } => {
                    slabs.insert(slab);
                }
                Placement::Direct => panic!("15 MiB is carved"),
            }
        }
        assert_eq!(slabs.into_iter().collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn a_later_small_request_fills_the_hole_an_earlier_big_one_left() {
        let mut p = Packer::new(SlabPolicy { direct_above: 64 * MIB, ..SlabPolicy::DENSE }).unwrap();
        assert_eq!(p.place(60 * MIB).unwrap(), Placement::NewSlab { slab: 0 });
        // 5 MiB does not fit the 4 MiB left of slab 0: slab 1
        assert_eq!(p.place(5 * MIB).unwrap(), Placement::NewSlab { slab: 1 });
        // 1 MiB does fit slab 0's tail: first fit goes back
        assert_eq!(p.place(MIB).unwrap(), Placement::Slab { slab: 0, offset: 60 * MIB });
    }

    #[test]
    fn requests_above_the_direct_limit_keep_their_own_allocation() {
        let mut p = packer();
        assert_eq!(p.place(16 * MIB).unwrap(), Placement::NewSlab { slab: 0 });
        assert_eq!(p.place(16 * MIB + 1).unwrap(), Placement::Direct);
        assert_eq!(p.place(50 * MIB).unwrap(), Placement::Direct);
        assert_eq!(p.totals(), (16 * MIB, 1));
    }

    #[test]
    fn no_two_ranges_overlap_every_range_stays_inside_its_slab() {
        // a deterministic mix of dense-weight sizes: tiny norms, 0.3-9 MiB matrices, the odd 2.5 MiB router
        let mut sizes = Vec::new();
        let mut state = 0x9e37_79b9u32;
        for i in 0..2000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let size = match i % 7 {
                0 => 2560 * 4,
                1 => 2560 * 512 * 2 / 1000 * 1000 + (state as usize % 4096),
                2 => 5 * MIB / 2,
                3 => 300 * 1024 + (state as usize % (200 * 1024)),
                _ => MIB / 2 + (state as usize % (9 * MIB)),
            };
            sizes.push(size.max(1));
        }
        let mut p = packer();
        let mut ranges: Vec<(usize, usize, usize)> = Vec::new(); // slab, start, end
        for &size in &sizes {
            match p.place(size).unwrap() {
                Placement::Slab { slab, offset } => ranges.push((slab, offset, offset + size)),
                Placement::NewSlab { slab } => ranges.push((slab, 0, size)),
                Placement::Direct => {}
            }
        }
        for &(_, start, end) in &ranges {
            assert!(start % 512 == 0 && end <= SlabPolicy::DENSE.slab_bytes);
        }
        let mut sorted = ranges.clone();
        sorted.sort();
        for pair in sorted.windows(2) {
            if pair[0].0 == pair[1].0 {
                assert!(pair[0].2 <= pair[1].1, "{pair:?} overlap");
            }
        }
    }

    #[test]
    fn packing_the_dense_weights_takes_much_less_device_memory_than_one_allocation_each() {
        // 36 GDN layers x (qkv 6.3 MiB, z 3.1, out 3.1, alpha/beta 0.01), 12 QSA x 6 matrices of 1.3-4.7 MiB, 48 routers of 2.5 MiB,
        // and 97 gated-residual triples of 0.3 MiB: all sizes the driver rounds one by one
        let mut sizes: Vec<usize> = Vec::new();
        for _ in 0..36 {
            sizes.extend([6_600_000, 3_300_000, 3_300_000, 10_240, 10_240, 4096, 4096, 4096, 4096]);
        }
        for _ in 0..12 {
            sizes.extend([4_900_000, 1_400_000, 1_400_000, 2_600_000, 650_000, 4_900_000, 2560 * 4, 2560 * 4, 2560 * 4, 2560 * 4]);
        }
        sizes.extend(std::iter::repeat_n(5 * MIB / 2, 48));
        sizes.extend(std::iter::repeat_n(330_000, 97 * 3));
        sizes.push(50 * MIB);
        sizes.push(2560 * 2560 * 2);
        let requested: usize = sizes.iter().sum();
        let separate: usize = sizes.iter().map(|&b| driver_bytes(b)).sum();
        let mut p = packer();
        let mut direct = 0usize;
        for &size in &sizes {
            if p.place(size).unwrap() == Placement::Direct {
                direct += driver_bytes(size);
            }
        }
        let (_, slabs) = p.totals();
        let packed = slabs * SlabPolicy::DENSE.slab_bytes + direct;
        assert!(separate > requested + 60 * MIB, "rounding must be visible in the model: {separate} vs {requested}");
        assert!(packed < separate - 60 * MIB, "packing saves the rounding: {packed} vs {separate}");
        // the holes behind the last items of each slab and the last slab's tail are the only cost
        assert!(packed <= requested + requested / 16 + SlabPolicy::DENSE.slab_bytes, "{packed} vs {requested}");
    }

    /// Needs a CUDA device (`cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored device_slab`).
    #[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn device_slab_views_keep_their_bytes_apart_and_charge_only_the_slab() {
        let driver = crate::Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
        let mut slabs = SlabAllocator::new(&context, SlabPolicy::DENSE).unwrap();
        let sizes = [4096usize, 3 * MIB, 700_001, 5 * MIB / 2, 17 * MIB, 1];
        let mut buffers = Vec::new();
        for (i, &size) in sizes.iter().enumerate() {
            let mut buffer = slabs.allocate(size).unwrap();
            assert_eq!(buffer.len(), size);
            let bytes: Vec<u8> = (0..size).map(|k| (k as u8).wrapping_mul(31).wrapping_add(i as u8 * 17 + 1)).collect();
            buffer.copy_from(&bytes).unwrap();
            buffers.push((buffer, bytes));
        }
        // only the first five are carved: the 17 MiB request keeps its own allocation
        assert_eq!(buffers.iter().filter(|(b, _)| b.is_carved()).count(), 5);
        let stats = slabs.stats();
        assert_eq!((stats.slabs, stats.carved, stats.direct), (1, 5, 1));
        assert_eq!(context.allocated_bytes(), SlabPolicy::DENSE.slab_bytes + 17 * MIB);
        for (buffer, bytes) in &buffers {
            let mut back = vec![0u8; bytes.len()];
            buffer.copy_to(&mut back).unwrap();
            assert!(&back == bytes, "a view read back different bytes");
        }
        // overwriting one view leaves its neighbours alone
        let (first, _) = &mut buffers[0];
        first.copy_from(&vec![0xAB; 4096]).unwrap();
        for (buffer, bytes) in buffers.iter().skip(1) {
            let mut back = vec![0u8; bytes.len()];
            buffer.copy_to(&mut back).unwrap();
            assert!(&back == bytes, "a neighbour changed");
        }
        for (buffer, _) in buffers {
            buffer.release().unwrap();
        }
        // the allocator still shares nothing: the slab goes with it
        slabs.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
}
