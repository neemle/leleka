//! Tests that complete MoE matrix spans equal the literal legacy 64-row tiles for every quantization layout
//! (routed and shared, gate/up and down), and that spans crossing a matrix boundary are refused.

use super::*;

/// Independent layout literals from upstream gguf_reader.hpp:
/// GU has ten 256-element blocks; Down has twenty 32-element
/// blocks or ten 64-element blocks. These are logical planner
/// descriptors, never admitted artifact identities or file fixtures.
/// kind, routed, Down, encoded row bytes, 64-row bytes, matrix bytes.
const LAYOUTS: [(u32, bool, bool, u64, u64, u64); 12] = [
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

/// What the planner must produce for one layout: bytes per encoded row, per 64-row tile and per matrix, and the rows.
struct Expected {
    stride: u64,
    tile_bytes: u64,
    matrix_bytes: u64,
    rows: u64,
}

#[test]
fn complete_moe_spans_match_literal_legacy_tiles_and_refuse_boundary_crossing() {
    for layout in LAYOUTS {
        check_layout(layout);
    }
}

fn check_layout((kind, routed, down, stride, tile_bytes, matrix_bytes): (u32, bool, bool, u64, u64, u64)) {
    let (columns, rows) = if down { (640, 2560) } else { (2560, 640) };
    let dimensions = if routed { vec![columns, rows, 512] } else { vec![columns, rows] };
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
    let experts: &[Option<u64>] = if routed { &[Some(0), Some(1), Some(511)] } else { &[None] };
    let expected = Expected { stride, tile_bytes, matrix_bytes, rows };
    for &layer_role in roles {
        let role = TensorRole::Layer { layer: 47, role: layer_role };
        for &expert in experts {
            check_expert(&tensor, role, expert, &expected);
        }
        check_selectors(&tensor, role, routed, rows);
    }
}

fn check_expert(tensor: &ResolvedTensor, role: TensorRole, expert: Option<u64>, e: &Expected) {
    let (rows, matrix_bytes) = (e.rows, e.matrix_bytes);
    let base = expert.unwrap_or(0) * matrix_bytes;
    assert_eq!(plan_stream_rows(tensor, role, 0, rows, expert).unwrap(), (base, matrix_bytes));
    // The literal legacy offsets cover every byte once, in order,
    // with no expert transition, tail, padding or hidden gap.
    for tile in 0..rows / 64 {
        let expected = (base + tile * e.tile_bytes, e.tile_bytes);
        assert_eq!(plan_rows(tensor, tile * 64, 64, expert).unwrap(), expected);
        assert_eq!(plan_stream_rows(tensor, role, tile * 64, 64, expert).unwrap(), expected);
    }
    assert_eq!(plan_row(tensor, rows - 1, expert).unwrap(), (base + matrix_bytes - e.stride, e.stride));
    for (first, count) in boundary_ranges(rows) {
        assert!(plan_stream_rows(tensor, role, first, count, expert).is_err());
    }
    let other_role = TensorRole::Layer { layer: 47, role: LayerRole::HcFfnNorm };
    assert!(plan_stream_rows(tensor, other_role, 0, rows, expert).is_err());
    assert!(plan_rows(tensor, 0, rows, expert).is_err());
    check_malformed(tensor, role, expert, e);
}

/// Ranges that cross a boundary or are empty, oversized, overflowing or not the whole matrix.
fn boundary_ranges(rows: u64) -> [(u64, u64); 9] {
    [
        (0, 0),
        (0, 65),
        (0, rows - 1),
        (0, rows + 1),
        (1, rows),
        (rows - 63, 64),
        (rows, 1),
        (u64::MAX, 64),
        (1, u64::MAX),
    ]
}

fn check_malformed(tensor: &ResolvedTensor, role: TensorRole, expert: Option<u64>, e: &Expected) {
    let base = expert.unwrap_or(0) * e.matrix_bytes;
    let refused = |malformed: &ResolvedTensor| assert!(plan_stream_rows(malformed, role, 0, e.rows, expert).is_err());
    let mut malformed = tensor.clone();
    malformed.dimensions[0] += 1;
    refused(&malformed);
    malformed = tensor.clone();
    malformed.dimensions[1] -= 1;
    refused(&malformed);
    malformed = tensor.clone();
    malformed.byte_length -= 1;
    refused(&malformed);
    malformed = tensor.clone();
    malformed.file_size = 4096 + base + e.matrix_bytes - 1;
    refused(&malformed);
    malformed = tensor.clone();
    malformed.absolute_start = u64::MAX - e.matrix_bytes + 1;
    malformed.file_size = u64::MAX;
    refused(&malformed);
}

/// A routed role needs an expert selector (in range, on a three-dimensional tensor); a shared one refuses it.
fn check_selectors(tensor: &ResolvedTensor, role: TensorRole, routed: bool, rows: u64) {
    let wrong_selector = if routed { None } else { Some(0) };
    assert!(plan_stream_rows(tensor, role, 0, rows, wrong_selector).is_err());
    if routed {
        assert!(plan_stream_rows(tensor, role, 0, rows, Some(512)).is_err());
        let mut malformed = tensor.clone();
        malformed.dimensions[2] = 511;
        assert!(plan_stream_rows(&malformed, role, 0, rows, Some(0)).is_err());
    }
}
