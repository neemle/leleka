//! Tests of physical_layout.rs.
use super::*;

/// `Records` is the ONLY bound the scalar view's raw `write` consults: a view holds no allocation of its own.
#[test]
fn records_borrow_rejects_null_and_unaligned_addresses() {
    assert!(Records::borrowed(0, 4096, 64).is_err());
    assert!(Records::borrowed(4096, 0, 64).is_err());
    assert!(Records::borrowed(4096 + 8, 4096, 64).is_err());
    assert!(Records::borrowed(4096, 4096 + 8, 64).is_err());
    assert!(Records::borrowed(4096, 8192, 64).is_ok());
}

#[test]
fn records_range_is_exact_and_overflow_safe() {
    let r = Records::borrowed(4096, 8192, 1024).unwrap();
    assert_eq!(r.range(0, 1024), Ok(4096));
    assert_eq!(r.range(1023, 1), Ok(4096 + 1023));
    assert_eq!(r.range(0, 0), Err(Error::InvalidSize));
    assert_eq!(r.range(0, 1025), Err(Error::InvalidSize));
    assert_eq!(r.range(1024, 1), Err(Error::InvalidSize));
    assert_eq!(r.range(usize::MAX, 2), Err(Error::InvalidSize));
    assert_eq!(r.range(2, usize::MAX), Err(Error::InvalidSize));
    assert_eq!(r.address(512, 8), Ok(8192 + 512));
    assert_eq!(r.address(512, 513), Err(Error::InvalidSize));
}

#[test]
fn records_address_arithmetic_never_wraps() {
    let host_top = usize::MAX & !(ALIGN - 1);
    let alias_top = !(ALIGN as u64 - 1);
    let r = Records::borrowed(host_top, alias_top, 1024).unwrap();
    assert_eq!(r.range(0, 8), Ok(host_top));
    assert_eq!(r.range(512, 8), Err(Error::InvalidSize));
    assert_eq!(r.address(0, 8), Ok(alias_top));
    assert_eq!(r.address(512, 8), Err(Error::InvalidSize));
}

#[test]
fn planned_bytes_matches_the_mapped_owner_formula() {
    for shape in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
        let row = 4 * shape.hc * shape.n;
        for t in 1..=MAX_T {
            for coupled in [false, true] {
                let records = t * 236 + 384 + if coupled { 64 + 4096 * 4 } else { 0 };
                assert_eq!(Records::planned_bytes(&shape, t, coupled), Ok(((records + 255) & !255) + t * row));
            }
        }
        assert!(Records::planned_bytes(&shape, 0, false).is_err());
        assert!(Records::planned_bytes(&shape, MAX_T + 1, true).is_err());
    }
}

/// The Flash-Next arena is the literal one of the upstream carve: the sizes the host had as literals.
#[test]
fn flash_next_arena_keeps_its_literal_sizes() {
    let l = Layout::new(1, DraftShape::FLASH_NEXT).unwrap();
    assert_eq!(l.sizes[5], 40960);
    assert_eq!(l.sizes[20], 49152);
    assert_eq!(l.sizes[26], 512 * 24 * 258 * 4);
    assert_eq!(l.sizes[31], 10 * 10240);
    assert_eq!(l.sizes[42], 10 * 1280 * 4 + 6912 + 2 * 1024 + 320);
    assert_eq!(l.sizes[43], 40960);
    assert_eq!(l.sizes[44], 5120);
    assert_eq!(Layout::extra_sizes(&DraftShape::FLASH_NEXT, 248_320, 1, true).unwrap()[1..3], [40960, 640]);
}

/// Every Qwen4 role of the arena fits its consumers: the tail views the full forward carves out of the arena
/// stay inside their roles, and no role shrinks below what the scalar path writes.
#[test]
fn qwen4_arena_roles_hold_their_tail_views() {
    let shape = DraftShape::QWEN4_35B;
    for t in 1..=MAX_T {
        let l = Layout::new(t, shape).unwrap();
        assert_eq!(l.sizes[5], t * 4 * shape.hc_width());
        assert_eq!(l.sizes[26], 512 * 16 * 258 * 4);
        assert_eq!(l.sizes[27], t * 256 * 4);
        assert_eq!(l.sizes[43], 4 * shape.hc_width());
        let mut end = 0;
        for (offset, size) in l.offsets.into_iter().zip(l.sizes) {
            assert!(offset >= end && offset % ALIGN == 0);
            end = offset + size;
        }
        assert!(end <= l.bytes);
    }
}
