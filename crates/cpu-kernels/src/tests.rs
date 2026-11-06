//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn scalar_is_always_available_and_best_is_supported() {
    assert!(Isa::Scalar.supported());
    let best = Dispatch::best();
    assert!(best.isa().supported());
    assert!(Isa::ALL.iter().all(|isa| *isa <= best.isa() || !isa.supported()));
}

#[test]
fn requests_force_exactly_the_named_level_or_fail() {
    assert_eq!(Dispatch::from_request(Some("scalar")).unwrap().isa(), Isa::Scalar);
    assert_eq!(Dispatch::from_request(Some(" SCALAR ")).unwrap().isa(), Isa::Scalar);
    assert_eq!(Dispatch::from_request(None).unwrap().isa(), Isa::detect_best());
    assert_eq!(Dispatch::from_request(Some("")).unwrap().isa(), Isa::detect_best());
    assert_eq!(
        Dispatch::from_request(Some("avx9000")).unwrap_err(),
        DispatchError::UnknownLevel("avx9000".into())
    );
    for isa in [Isa::Avx2, Isa::AvxVnni] {
        let result = Dispatch::from_request(Some(isa.name()));
        if isa.supported() {
            assert_eq!(result.unwrap().isa(), isa);
        } else {
            assert_eq!(result.unwrap_err(), DispatchError::Unsupported(isa));
        }
    }
}

#[test]
fn names_round_trip() {
    for isa in Isa::ALL {
        assert_eq!(Isa::parse(isa.name()), Some(isa));
    }
    assert_eq!(Isa::parse("avxvnni"), Some(Isa::AvxVnni));
}
