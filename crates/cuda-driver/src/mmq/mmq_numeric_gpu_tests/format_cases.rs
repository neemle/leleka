//! Per-format test cases of the MMQ numeric GPU tests: loads each case from the receipt and checks that its recorded
//! geometry, grid and provenance flags match what the closed fixture expects before any kernel runs.

use super::{Case, Receipt, field, finite, integer};

/// (kind, rows, columns, raw weight bytes, zero tail bytes) of one format.
type Shape = (u32, usize, usize, usize, usize);

pub(super) fn cases(receipt: &Receipt, shape: Shape) -> (Vec<u8>, Vec<Case>) {
    let (kind, rows, columns, raw, tail) = shape;
    let weights = receipt.read(&format!("type{kind}-t4/weights.bin"));
    assert_eq!(weights.len(), raw);
    let mut cases = Vec::new();
    for tokens in [4_u32, 16, 64] {
        cases.push(load_case(receipt, &weights, (kind, rows, columns, raw, tail), tokens));
    }
    (weights, cases)
}

fn load_case(receipt: &Receipt, weights: &[u8], shape: Shape, tokens: u32) -> Case {
    let (kind, rows, columns, _, _) = shape;
    let prefix = format!("type{kind}-t{tokens}");
    let read = |name| receipt.read(&format!("{prefix}/{name}"));
    assert_eq!(read("weights.bin"), weights, "same matrix once per format");
    let input = read("input.f32");
    let q8 = read("reference_q8.bin");
    let adaptive = read("reference_streamk.f32");
    let fixed = read("reference_fixed_j64_streamk.f32");
    let metadata = String::from_utf8(read("metadata.json")).unwrap();
    let padded = columns.div_ceil(512) * 512;
    check_metadata(&metadata, shape, tokens);
    assert_eq!(input.len(), columns * tokens as usize * 4);
    finite(&input);
    assert_eq!(adaptive.len(), rows * tokens as usize * 4);
    finite(&adaptive);
    assert_eq!(fixed.len(), adaptive.len());
    finite(&fixed);
    finite(&read("reference_tiling.f32"));
    assert_eq!(q8.len(), padded / 128 * tokens as usize * 144 + 9216);
    assert!(q8[q8.len() - 9216..].iter().all(|b| *b == 0));
    for block in q8[..q8.len() - 9216].as_chunks::<144>().0 {
        finite(&block[..16]);
    }
    Case { tokens, input, q8, adaptive, fixed, metadata }
}

/// The recorded geometry, grid and provenance flags of a case match what the closed fixture expects.
fn check_metadata(metadata: &str, shape: Shape, tokens: u32) {
    check_geometry(metadata, shape, tokens);
    let (_, rows, _, _, _) = shape;
    let sms = integer(metadata, "nsm");
    assert!((1..=256).contains(&sms));
    let tiles = rows / 128;
    let grid = if 100 * tiles / (sms * tiles.div_ceil(sms)) >= 90 { tiles } else { sms };
    for key in ["original_streamk_grid", "fixed_j64_streamk_grid"] {
        assert_eq!(integer(metadata, key), grid);
    }
    for key in ["original_streamk_fixup", "fixed_j64_streamk_fixup"] {
        assert_eq!(field(metadata, key), if tiles.is_multiple_of(grid) { "false" } else { "true" });
    }
    assert_eq!(integer(metadata, "auxiliary_tiling_grid"), tiles);
    for key in ["original_first", "input_column_major", "inputs_weights_unchanged", "model_free"] {
        assert_eq!(field(metadata, key), "true");
    }
}

fn check_geometry(metadata: &str, (kind, rows, columns, raw, tail): Shape, tokens: u32) {
    let padded = columns.div_ceil(512) * 512;
    let selected_j = (tokens as usize).max(8);
    let shared = 40992 + (selected_j - 8) * 132 + usize::from(kind == 22) * 4096;
    for (key, expected) in [
        ("type", kind as usize),
        ("k", columns),
        ("m", rows),
        ("tokens", tokens as usize),
        ("weight_bytes", raw),
        ("weight_zero_tail", tail),
        ("q8_bytes", padded / 128 * tokens as usize * 144 + 9216),
        ("q8_payload_bytes", padded / 128 * tokens as usize * 144),
        ("q8_zero_tail", 9216),
        ("original_selected_j", selected_j),
        ("original_i", 128),
        ("original_nthreads", 256),
        ("shared", shared),
        ("fixed_j64_shared", 48384 + usize::from(kind == 22) * 4096),
    ] {
        assert_eq!(integer(metadata, key), expected, "metadata {key}");
    }
}
