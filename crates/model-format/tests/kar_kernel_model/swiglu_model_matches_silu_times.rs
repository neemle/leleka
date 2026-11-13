//! Tests of mod by topic (moved out of the test file by STRA-338):
//! swiglu_model_matches_silu_times_up_and_flags_nonfinite, windows_beyond_four_gib_elements_use_exact_u64_addressing.

use super::{
    KarNestedRecord, MAX_LEVEL, MIN_LEVEL, Rng, STATUS_BAD_ARGUMENT, STATUS_NONFINITE_OUTPUT, VirtualArchive,
    assert_bits_eq, direct_element, kernel_decode, kernel_swiglu, plan_window, round_up,
};

#[test]
fn swiglu_model_matches_silu_times_up_and_flags_nonfinite() {
    let gate = [0.0f32, 1.0, -1.0, 2.5, -30.0, 8.0];
    let up = [3.0f32, 0.5, 2.0, -1.0, 4.0, 0.25];
    let mut act = [0f32; 6];
    assert_eq!(kernel_swiglu(&gate, &up, &mut act), 0);
    for ((a, g), u) in act.iter().zip(gate).zip(up) {
        let silu = f64::from(g) / (1.0 + (-f64::from(g)).exp());
        let want = silu * f64::from(u);
        assert!((f64::from(*a) - want).abs() <= want.abs() * 1e-6 + 1e-30, "{g} {u}");
    }
    assert_eq!(act[0], 0.0); // silu(0) = 0
    let mut one = [0f32];
    assert_eq!(kernel_swiglu(&[f32::NAN], &[1.0], &mut one), STATUS_NONFINITE_OUTPUT);
    assert_eq!(kernel_swiglu(&[], &[], &mut one), STATUS_BAD_ARGUMENT);
    assert_eq!(kernel_swiglu(&[1.0], &[1.0, 2.0], &mut one), STATUS_BAD_ARGUMENT);
}

use crate::kar_levels::stage_window;

const HUGE_GROUP: u64 = 96;
const HUGE_SECTION: u64 = 0x1_0000_0000;

/// A 3-D expert bank of 4096*4096*512 = 8.6e9 elements (> 2^32), group 96 so
/// group boundaries never line up with the 32-element words.
fn huge_record(dims: &[u64; 3]) -> KarNestedRecord {
    let n: u64 = dims.iter().product();
    let n_padded = n.div_ceil(HUGE_GROUP) * HUGE_GROUP;
    let stored = 5u8;
    let scales_bytes = n_padded / HUGE_GROUP * 2;
    let books_offset = round_up(HUGE_SECTION + scales_bytes, 16);
    let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
    let planes_offset = round_up(books_offset + books_bytes, 16);
    let stride = round_up(n_padded / 32 * 4, 16);
    assert!(stride < u64::from(u32::MAX));
    KarNestedRecord {
        name: "huge".into(),
        dimensions: dims.to_vec(),
        n_elements: n,
        n_padded,
        group: HUGE_GROUP as u32,
        planes_stored: stored,
        planes_min: 2,
        planes_max: stored,
        nesting: 0,
        section_offset: HUGE_SECTION,
        section_bytes: planes_offset + u64::from(stored) * stride - HUGE_SECTION,
        scales_offset: HUGE_SECTION,
        scales_bytes,
        books_offset,
        books_bytes,
        planes_offset,
        plane_stride_bytes: stride as u32,
    }
}

/// A bounded window of one expert at one level.
struct HugeWindow {
    level: u8,
    expert: u64,
    start: u64,
    count: u64,
}

fn assert_huge_window_decodes_exactly(v: &VirtualArchive<'_>, w: &HugeWindow) {
    let (level, expert, start, count) = (w.level, w.expert, w.start, w.count);
    let record = v.r;
    let plan = plan_window(record, level, start, count).unwrap();
    assert_eq!(u64::from(plan.params.head32), start % 32);
    assert_eq!(u64::from(plan.params.head_group), start % HUGE_GROUP);
    assert_eq!(plan.first_word, start / 32);
    assert!(plan.planes.iter().all(|p| p.archive_offset >= record.planes_offset));
    let packet = stage_window(v, &plan).unwrap();
    let mut out = vec![f32::from_bits(0xdead_beef); count as usize];
    assert_eq!(kernel_decode(&plan.params, &packet, &mut out), 0, "L{level}");
    let want: Vec<f32> = (start..start + count).map(|e| direct_element(v, level, e)).collect();
    assert_bits_eq(&out, &want, &format!("L{level} expert {expert} {start}+{count}"));
}

fn assert_final_partial_group_decodes_exactly(v: &VirtualArchive<'_>, level: u8) {
    let n = v.r.n_elements;
    let plan = plan_window(v.r, level, n - 5, 5).unwrap();
    let packet = stage_window(v, &plan).unwrap();
    let mut out = vec![0f32; 5];
    assert_eq!(kernel_decode(&plan.params, &packet, &mut out), 0);
    let want: Vec<f32> = (n - 5..n).map(|e| direct_element(v, level, e)).collect();
    assert_bits_eq(&out, &want, &format!("L{level} tail"));
}

#[test]
fn windows_beyond_four_gib_elements_use_exact_u64_addressing() {
    let dims = [4096u64, 4096, 512];
    let record = huge_record(&dims);
    record.validate().unwrap();
    assert!(record.n_elements > u64::from(u32::MAX) && record.section_offset + record.section_bytes > 1 << 33);
    let v = VirtualArchive { r: &record };
    let mut rng = Rng(0x4b1d_f00d_0007);
    let (rows, columns) = (dims[1], dims[0]);
    for level in MIN_LEVEL..=MAX_LEVEL {
        // First, a middle and the last expert, whole matrices are 16.7M elements
        // (the launch bound), so check bounded sub-windows inside each too.
        for expert in [0u64, 255, 511] {
            let base = expert * rows * columns;
            for _ in 0..6 {
                let start = base + rng.below(rows * columns - 700);
                let count = rng.range(1, 700);
                assert_huge_window_decodes_exactly(&v, &HugeWindow { level, expert, start, count });
            }
        }
        // The very last elements of the record (partial final group).
        assert_final_partial_group_decodes_exactly(&v, level);
    }
}
