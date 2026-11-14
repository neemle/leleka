//! Tests of the device slab packer: policy validation, in-order aligned placement, hole reuse, direct allocations
//! above the limit, no overlapping ranges, the device memory saved for dense weights, and byte isolation of slab views.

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

/// A deterministic mix of dense-weight sizes: tiny norms, 0.3-9 MiB matrices, the odd 2.5 MiB router.
fn mixed_dense_weight_sizes() -> Vec<usize> {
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
    sizes
}

/// The (slab, start, end) of every carved request, in arrival order.
fn place_all(p: &mut Packer, sizes: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut ranges = Vec::new();
    for &size in sizes {
        match p.place(size).unwrap() {
            Placement::Slab { slab, offset } => ranges.push((slab, offset, offset + size)),
            Placement::NewSlab { slab } => ranges.push((slab, 0, size)),
            Placement::Direct => {}
        }
    }
    ranges
}

fn assert_ranges_aligned_and_disjoint(ranges: &[(usize, usize, usize)]) {
    for &(_, start, end) in ranges {
        assert!(start % 512 == 0 && end <= SlabPolicy::DENSE.slab_bytes);
    }
    let mut sorted = ranges.to_vec();
    sorted.sort();
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            assert!(pair[0].2 <= pair[1].1, "{pair:?} overlap");
        }
    }
}

#[test]
fn no_two_ranges_overlap_every_range_stays_inside_its_slab() {
    let sizes = mixed_dense_weight_sizes();
    let mut p = packer();
    let ranges = place_all(&mut p, &sizes);
    assert_ranges_aligned_and_disjoint(&ranges);
}

/// 36 GDN layers x (qkv 6.3 MiB, z 3.1, out 3.1, alpha/beta 0.01), 12 QSA x 6 matrices of 1.3-4.7 MiB, 48 routers
/// of 2.5 MiB, and 97 gated-residual triples of 0.3 MiB: all sizes the driver rounds one by one.
fn model_dense_weight_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> = Vec::new();
    for _ in 0..36 {
        sizes.extend([6_600_000, 3_300_000, 3_300_000, 10_240, 10_240, 4096, 4096, 4096, 4096]);
    }
    for _ in 0..12 {
        sizes.extend([
            4_900_000,
            1_400_000,
            1_400_000,
            2_600_000,
            650_000,
            4_900_000,
            2560 * 4,
            2560 * 4,
            2560 * 4,
            2560 * 4,
        ]);
    }
    sizes.extend(std::iter::repeat_n(5 * MIB / 2, 48));
    sizes.extend(std::iter::repeat_n(330_000, 97 * 3));
    sizes.push(50 * MIB);
    sizes.push(2560 * 2560 * 2);
    sizes
}

/// The device bytes the packer would take for `sizes`: its slabs plus the rounded direct allocations.
fn packed_device_bytes(sizes: &[usize]) -> usize {
    let mut p = packer();
    let mut direct = 0usize;
    for &size in sizes {
        if p.place(size).unwrap() == Placement::Direct {
            direct += driver_bytes(size);
        }
    }
    let (_, slabs) = p.totals();
    slabs * SlabPolicy::DENSE.slab_bytes + direct
}

#[test]
fn packing_the_dense_weights_takes_much_less_device_memory_than_one_allocation_each() {
    let sizes = model_dense_weight_sizes();
    let requested: usize = sizes.iter().sum();
    let separate: usize = sizes.iter().map(|&b| driver_bytes(b)).sum();
    let packed = packed_device_bytes(&sizes);
    assert!(separate > requested + 60 * MIB, "rounding must be visible in the model: {separate} vs {requested}");
    assert!(packed < separate - 60 * MIB, "packing saves the rounding: {packed} vs {separate}");
    // the holes behind the last items of each slab and the last slab's tail are the only cost
    assert!(packed <= requested + requested / 16 + SlabPolicy::DENSE.slab_bytes, "{packed} vs {requested}");
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type Views<'ctx> = Vec<(DeviceSlice<'ctx>, Vec<u8>)>;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn allocate_and_fill<'ctx>(slabs: &mut SlabAllocator<'ctx>, sizes: &[usize]) -> Views<'ctx> {
    let mut buffers = Vec::new();
    for (i, &size) in sizes.iter().enumerate() {
        let mut buffer = slabs.allocate(size).unwrap();
        assert_eq!(buffer.len(), size);
        let bytes: Vec<u8> = (0..size).map(|k| (k as u8).wrapping_mul(31).wrapping_add(i as u8 * 17 + 1)).collect();
        buffer.copy_from(&bytes).unwrap();
        buffers.push((buffer, bytes));
    }
    buffers
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn assert_views_read_back(buffers: &[(DeviceSlice<'_>, Vec<u8>)], skip: usize, what: &str) {
    for (buffer, bytes) in buffers.iter().skip(skip) {
        let mut back = vec![0u8; bytes.len()];
        buffer.copy_to(&mut back).unwrap();
        assert!(&back == bytes, "{what}");
    }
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
    let mut buffers = allocate_and_fill(&mut slabs, &sizes);
    // only the first five are carved: the 17 MiB request keeps its own allocation
    assert_eq!(buffers.iter().filter(|(b, _)| b.is_carved()).count(), 5);
    let stats = slabs.stats();
    assert_eq!((stats.slabs, stats.carved, stats.direct), (1, 5, 1));
    assert_eq!(context.allocated_bytes(), SlabPolicy::DENSE.slab_bytes + 17 * MIB);
    assert_views_read_back(&buffers, 0, "a view read back different bytes");
    // overwriting one view leaves its neighbours alone
    let (first, _) = &mut buffers[0];
    first.copy_from(&vec![0xAB; 4096]).unwrap();
    assert_views_read_back(&buffers, 1, "a neighbour changed");
    for (buffer, _) in buffers {
        buffer.release().unwrap();
    }
    // the allocator still shares nothing: the slab goes with it
    slabs.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
}
