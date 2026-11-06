//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn a_missing_library_is_a_load_error() {
    let err = OpenVino::load(std::path::Path::new("definitely-not-there-openvino_c.dll"))
        .err()
        .unwrap();
    assert!(matches!(err, Error::Load(_)), "{err}");
}

#[test]
fn element_sizes() {
    assert_eq!(Element::F16.bytes(), 2);
    assert_eq!(Element::I8.bytes(), 1);
    assert_eq!(Element::F32.bytes(), 4);
}
