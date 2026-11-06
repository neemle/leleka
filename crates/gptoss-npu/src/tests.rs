//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn shifted_columns_are_divided_by_powers_of_two() {
    let mut v = vec![8.0f32, 8.0, 8.0, 4.0, 4.0, 4.0];
    scale_columns(&mut v, 3, &[0, 1, 3]);
    assert_eq!(v, vec![8.0, 4.0, 1.0, 4.0, 2.0, 0.5]);
}
