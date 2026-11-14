//! Tests of `tests` by topic: weight_sizes_are_the_original_tensor_shapes,
//! construction_refuses_unsupported_geometry_and_policy.

use super::{
    KV, OriginalVerifyQsaBinding, OriginalVerifyQsaPolicy, QsaWindow, identity, max_blocks, scratch_floats, setup,
    test_geometry,
};

#[test]
fn weight_sizes_are_the_original_tensor_shapes() {
    let g = test_geometry();
    assert_eq!(OriginalVerifyQsaBinding::sizes(&g), [1024, 1024, 512, 128 * 2560 * 2, 512 * 2560 * 2]);
    assert_eq!(max_blocks(&g), 1026);
    assert_eq!(scratch_floats(&g), 204_400);
    assert!(KV.validate(&g).is_ok());
}

#[test]
fn construction_refuses_unsupported_geometry_and_policy() {
    let (m, g) = setup();
    let mut bad = g;
    bad.selection = 2048;
    assert!(QsaWindow::new(&m, bad, OriginalVerifyQsaPolicy::mode17(), identity()).is_err());
    let mut p = OriginalVerifyQsaPolicy::mode17();
    p.kv_q4 = true;
    assert!(QsaWindow::new(&m, g, p, identity()).is_err());
}
