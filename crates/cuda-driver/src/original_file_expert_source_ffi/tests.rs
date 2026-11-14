//! Tests of the pinned/host arena boundary: write, part and overwrite stay inside the block, copy records refuse
//! overlap, empty, null or oversize pieces, and the partial-pin cap parses a positive prefix or falls back to 24 GiB.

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
