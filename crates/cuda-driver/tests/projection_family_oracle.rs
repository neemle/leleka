//! Independent geometry expectations frozen from native layouts, not candidate output.
//! Numeric acceptance is the separately executed pinned native GPU oracle.
#[allow(dead_code)]
pub const LAYOUTS: [(usize, usize); 8] = [
    (32, 34),
    (256, 144),
    (256, 98),
    (256, 110),
    (256, 82),
    (32, 18),
    (256, 136),
    (64, 18),
];
#[allow(dead_code)]
pub const TAILS: [(usize, usize, usize); 7] = [
    (32, 36, 1),
    (64, 72, 1),
    (96, 108, 1),
    (224, 252, 1),
    (256, 288, 1),
    (288, 324, 2),
    (640, 720, 3),
];
#[test]
fn frozen_tail_expectations_are_whole_warps() {
    for (n, bytes, blocks) in TAILS {
        assert_eq!(n % 32, 0);
        assert_eq!(bytes / 36, n / 32);
        assert!(blocks * 256 >= n && (blocks - 1) * 256 < n);
    }
}
#[test]
fn packed_alternating_block_alignment_is_not_u32() {
    for (_, bytes) in LAYOUTS {
        assert_eq!(bytes % 2, 0);
    }
    for index in [0, 2, 3, 4, 5, 7] {
        assert_eq!(LAYOUTS[index].1 % 4, 2);
    }
}
