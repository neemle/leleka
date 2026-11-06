//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
fn fixture(rows: usize, blocks: usize, salt: u8) -> Vec<u8> {
    let mut bytes = vec![0; rows * blocks * 18];
    for row in 0..rows {
        for block in 0..blocks {
            let at = (row * blocks + block) * 18;
            // Independent byte labels, including signedzero/subnormal scales.
            let half = [0x8000u16, 0x0001, 0x3c00, 0xbc00][block % 4];
            bytes[at..at + 2].copy_from_slice(&half.to_le_bytes());
            for lane in 0..16 {
                bytes[at + 2 + lane] = salt
                    .wrapping_add(row as u8)
                    .wrapping_add((block * 3 + lane) as u8);
            }
        }
    }
    bytes
}
#[test]
fn mtp_experts_new_gate_up_tiles_preserve_every_label() {
    let gate = fixture(16, 40, 11);
    let up = fixture(16, 40, 97);
    let tile = gate_up_tile(&gate, &up).unwrap();
    assert_eq!((tile.codes.len(), tile.scales.len()), (20480, 2560));
    for row in 0..16 {
        for (kind, source) in [&gate, &up].into_iter().enumerate() {
            for block in 0..40 {
                let input = (row * 40 + block) * 18;
                let packed = (2 * row + kind) * 40 + block;
                assert_eq!(
                    &tile.scales[packed * 2..packed * 2 + 2],
                    &source[input..input + 2]
                );
                assert_eq!(
                    &tile.codes[packed * 16..packed * 16 + 16],
                    &source[input + 2..input + 18]
                );
            }
        }
    }
}
#[test]
fn mtp_experts_new_down_tiles_preserve_every_label() {
    let rows = fixture(64, 10, 37);
    let tile = down_tile(&rows).unwrap();
    assert_eq!((tile.codes.len(), tile.scales.len()), (10240, 1280));
    for block in 0..640 {
        assert_eq!(
            &tile.scales[block * 2..block * 2 + 2],
            &rows[block * 18..block * 18 + 2]
        );
        assert_eq!(
            &tile.codes[block * 16..block * 16 + 16],
            &rows[block * 18 + 2..block * 18 + 18]
        );
    }
}
#[test]
fn mtp_experts_new_adapter_refuses_shape_and_nonfinite_scales() {
    let gate = fixture(16, 40, 3);
    assert!(matches!(
        gate_up_tile(&gate[..gate.len() - 1], &gate),
        Err(Error::InvalidDimension)
    ));
    assert!(matches!(down_tile(&[0; 1]), Err(Error::InvalidDimension)));
    for raw in [0x7c00u16, 0xfc00, 0x7e00] {
        let mut bad = gate.clone();
        let last = bad.len() - 18;
        bad[last..last + 2].copy_from_slice(&raw.to_le_bytes());
        assert!(matches!(gate_up_tile(&bad, &gate), Err(Error::NonFinite)));
    }
}
#[test]
fn mtp_experts_new_route_refuses_duplicate_range_and_weights() {
    let ids = [511, 0, 31, 7, 9, 255, 256, 3, 4, 5];
    let weights = [0.1; K];
    assert_eq!(
        validate_route(ids, &weights).unwrap(),
        ids.map(|id| id as u32)
    );
    for (slot, value) in [(9, -1), (9, 512), (9, 511)] {
        let mut bad = ids;
        bad[slot] = value;
        assert_eq!(validate_route(bad, &weights), Err(Error::InvalidExpert));
    }
    for value in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
        let mut bad = weights;
        bad[9] = value;
        assert_eq!(validate_route(ids, &bad), Err(Error::NonFinite));
    }
}
