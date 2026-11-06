//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;

#[test]
fn complete_moe_spans_match_literal_legacy_tiles_and_refuse_boundary_crossing() {
    // Independent layout literals from upstream gguf_reader.hpp:
    // GU has ten 256-element blocks; Down has twenty 32-element
    // blocks or ten 64-element blocks. These are logical planner
    // descriptors, never admitted artifact identities or file fixtures.
    // kind, routed, Down, encoded row bytes, 64-row bytes, matrix bytes.
    let layouts = [
        (18, true, false, 980, 62_720, 627_200),
        (21, true, false, 1100, 70_400, 704_000),
        (22, true, false, 820, 52_480, 524_800),
        (23, true, false, 1360, 87_040, 870_400),
        (20, true, true, 360, 23_040, 921_600),
        (42, true, true, 180, 11_520, 460_800),
        (12, false, false, 1440, 92_160, 921_600),
        (13, false, false, 1760, 112_640, 1_126_400),
        (14, false, false, 2100, 134_400, 1_344_000),
        (23, false, false, 1360, 87_040, 870_400),
        (20, false, true, 360, 23_040, 921_600),
        (8, false, true, 680, 43_520, 1_740_800),
    ];
    for (kind, routed, down, stride, tile_bytes, matrix_bytes) in layouts {
        let (columns, rows) = if down { (640, 2560) } else { (2560, 640) };
        let dimensions = if routed {
            vec![columns, rows, 512]
        } else {
            vec![columns, rows]
        };
        let byte_length = matrix_bytes * if routed { 512 } else { 1 };
        let tensor = ResolvedTensor {
            shard: 0,
            tensor_number: 0,
            name: "independent.logical.moe.span".to_owned(),
            kind,
            dimensions,
            absolute_start: 4096,
            byte_length,
            file_size: 4096 + byte_length,
        };
        let roles: &[LayerRole] = match (routed, down) {
            (true, false) => &[LayerRole::FfnGateExperts, LayerRole::FfnUpExperts],
            (true, true) => &[LayerRole::FfnDownExperts],
            (false, false) => &[LayerRole::FfnGateShared, LayerRole::FfnUpShared],
            (false, true) => &[LayerRole::FfnDownShared],
        };
        let experts: &[Option<u64>] = if routed {
            &[Some(0), Some(1), Some(511)]
        } else {
            &[None]
        };
        for &layer_role in roles {
            let role = TensorRole::Layer {
                layer: 47,
                role: layer_role,
            };
            for &expert in experts {
                let base = expert.unwrap_or(0) * matrix_bytes;
                assert_eq!(
                    plan_stream_rows(&tensor, role, 0, rows, expert).unwrap(),
                    (base, matrix_bytes)
                );
                // The literal legacy offsets cover every byte once, in order,
                // with no expert transition, tail, padding or hidden gap.
                for tile in 0..rows / 64 {
                    let expected = (base + tile * tile_bytes, tile_bytes);
                    assert_eq!(plan_rows(&tensor, tile * 64, 64, expert).unwrap(), expected);
                    assert_eq!(
                        plan_stream_rows(&tensor, role, tile * 64, 64, expert).unwrap(),
                        expected
                    );
                }
                assert_eq!(
                    plan_row(&tensor, rows - 1, expert).unwrap(),
                    (base + matrix_bytes - stride, stride)
                );
                for (first, count) in [
                    (0, 0),
                    (0, 65),
                    (0, rows - 1),
                    (0, rows + 1),
                    (1, rows),
                    (rows - 63, 64),
                    (rows, 1),
                    (u64::MAX, 64),
                    (1, u64::MAX),
                ] {
                    assert!(plan_stream_rows(&tensor, role, first, count, expert).is_err());
                }
                let other_role = TensorRole::Layer {
                    layer: 47,
                    role: LayerRole::HcFfnNorm,
                };
                assert!(plan_stream_rows(&tensor, other_role, 0, rows, expert).is_err());
                assert!(plan_rows(&tensor, 0, rows, expert).is_err());

                let mut malformed = tensor.clone();
                malformed.dimensions[0] += 1;
                assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                malformed = tensor.clone();
                malformed.dimensions[1] -= 1;
                assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                malformed = tensor.clone();
                malformed.byte_length -= 1;
                assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                malformed = tensor.clone();
                malformed.file_size = 4096 + base + matrix_bytes - 1;
                assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                malformed = tensor.clone();
                malformed.absolute_start = u64::MAX - matrix_bytes + 1;
                malformed.file_size = u64::MAX;
                assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
            }
            let wrong_selector = if routed { None } else { Some(0) };
            assert!(plan_stream_rows(&tensor, role, 0, rows, wrong_selector).is_err());
            if routed {
                assert!(plan_stream_rows(&tensor, role, 0, rows, Some(512)).is_err());
                let mut malformed = tensor.clone();
                malformed.dimensions[2] = 511;
                assert!(plan_stream_rows(&malformed, role, 0, rows, Some(0)).is_err());
            }
        }
    }
}
