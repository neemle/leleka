use super::{Geometry, shared_ok};
use crate::DraftShape;

fn geometry(shared: u32) -> Geometry {
    Geometry { grid: [1, 1, 1], block: [256, 1, 1], shared, stream: 1 }
}

#[test]
fn flash_next_shared_sizes_are_the_literal_ones() {
    let n = DraftShape::FLASH_NEXT.n;
    assert_eq!(n, 2560);
    let admitted: Vec<u32> = (0..=90_000).filter(|s| shared_ok(*s, n)).collect();
    let literal: Vec<u32> = std::iter::once(0)
        .chain((1..=8).flat_map(|t| [t * 5120, t * 10240]))
        .collect::<std::collections::BTreeSet<u32>>()
        .into_iter()
        .collect();
    assert_eq!(admitted, literal);
}

#[test]
fn qwen4_shared_sizes_follow_the_hidden_width() {
    let n = DraftShape::QWEN4_35B.n;
    assert_eq!(n, 2048);
    for t in 1..=8u32 {
        assert!(shared_ok(t * 8192, n) && shared_ok(t * 4096, n), "{t} tokens");
    }
    assert!(!shared_ok(10240, n) && !shared_ok(8192 * 9, n));
}

#[test]
fn every_chunk_the_scalar_gr_record_can_launch_is_admitted_for_both_models() {
    for shape in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
        let n = shape.n;
        // `record_gr`: a token's tile is the whole hidden row (plain and staged) or half of it (sm75 plain), f32.
        for per_token in [n * 4, (n / 2) * 4] {
            for tokens in 1..=8usize {
                assert!(shared_ok((tokens * per_token) as u32, n), "n {n}, {tokens} tokens of {per_token} bytes");
            }
        }
    }
}

#[test]
fn nothing_but_zero_is_admitted_before_the_down_kernel_is_configured() {
    assert!(geometry(0).validate(0).is_ok());
    assert!(geometry(10240).validate(0).is_err());
    assert!(geometry(10240).validate(2560).is_ok());
    assert!(geometry(10240).validate(2048).is_err());
}
