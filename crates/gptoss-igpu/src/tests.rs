//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn halves_round_trip_through_words() {
    let halves = [1u16, 2, 0xFFFF, 0x8000, 7, 9];
    assert_eq!(unpack_halves(&pack_halves(&halves)), halves);
    assert_eq!(pack_halves(&[0x1234, 0xABCD]), vec![0xABCD_1234]);
}
