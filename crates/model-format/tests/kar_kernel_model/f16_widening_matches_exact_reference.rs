//! Tests of mod by topic (moved out of the test file by STRA-338):
//! f16_widening_matches_exact_reference_for_every_bit_pattern,
//! kernel_matches_cpu_oracle_over_random_records_levels_2_to_5,
//! kernel_matches_oracle_on_alignment_edges_and_partial_last_group, multi_block_ranges_cross_block_boundaries_exactly
//! ....

use super::{
    BLOCK_THREADS, Fixture, KarNestedRecord, KernelModelError, MAX_LEVEL, MAX_RANGE_ELEMENTS, MIN_LEVEL, Nesting, Rng,
    SECTION_OFFSET, WindowPlan, assert_bits_eq, decode_grid, decode_params_valid, f16_to_f32, fixture, oracle,
    plan_window, round16, run_kernel,
};

// ---------------------------------------------------------------- tests
#[test]
fn f16_widening_matches_exact_reference_for_every_bit_pattern() {
    for bits in 0..=u16::MAX {
        let sign = if bits & 0x8000 != 0 { -1.0f64 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f64::from(bits & 0x3ff);
        let got = f16_to_f32(bits);
        if exponent == 31 {
            assert_eq!(got.is_nan(), mantissa != 0.0, "{bits:#06x}");
            assert_eq!(got.is_infinite(), mantissa == 0.0, "{bits:#06x}");
            assert_eq!(got.is_sign_negative(), sign < 0.0);
            continue;
        }
        let reference =
            if exponent == 0 { mantissa * 2f64.powi(-24) } else { (1024.0 + mantissa) * 2f64.powi(exponent - 25) };
        let want = (sign * reference) as f32; // exact: every f16 is an f32
        assert_eq!(got.to_bits(), want.to_bits(), "{bits:#06x}");
    }
}

/// One random record: tiny, group-straddling and multi-block tensors alternate with the round.
struct RandomRecord {
    fixture: Fixture,
    n: u64,
    group: u32,
}

fn random_record(rng: &mut Rng, level: u8, round: u32) -> RandomRecord {
    let groups = [32u32, 64, 96, 128, 256, 1024];
    let group = groups[rng.below(groups.len() as u64) as usize];
    // Mix tiny, group-straddling and multi-block tensors.
    let n = match round % 4 {
        0 => rng.range(1, 70),
        1 => rng.range(1, 3 * u64::from(group) + 5),
        2 => rng.range(300, 2600),
        _ => rng.range(700, 6000),
    };
    let stored = rng.range(u64::from(level), 5) as u8;
    let min = rng.range(2, u64::from(level)) as u8;
    let max = rng.range(u64::from(level), u64::from(stored)) as u8;
    let fixture = fixture(rng, "t", &[n], Nesting::new(group, stored, min, max));
    RandomRecord { fixture, n, group }
}

/// Twelve random windows of one record, each equal to the oracle; returns the number of cases.
fn assert_random_windows_match_the_oracle(rng: &mut Rng, rec: &RandomRecord, level: u8) -> usize {
    let (f, n, group) = (&rec.fixture, rec.n, rec.group);
    let mut cases = 0usize;
    for _ in 0..12 {
        let start = rng.below(n);
        let count = rng.range(1, n - start);
        let (plan, got, status) = run_kernel(f, level, start, count);
        assert_eq!(status, 0);
        let want = oracle(&f.archive, &f.record, level, start as usize, count as usize).unwrap();
        assert_bits_eq(&got, &want, &format!("L{level} g{group} n{n} start{start} count{count}"));
        assert_eq!(plan.params.level, u32::from(level));
        cases += 1;
    }
    cases
}

#[test]
fn kernel_matches_cpu_oracle_over_random_records_levels_2_to_5() {
    let mut rng = Rng(0x5eed_0001_cafe_f00d);
    let mut cases = 0usize;
    for level in MIN_LEVEL..=MAX_LEVEL {
        for round in 0..60 {
            let rec = random_record(&mut rng, level, round);
            cases += assert_random_windows_match_the_oracle(&mut rng, &rec, level);
        }
    }
    assert_eq!(cases, 4 * 60 * 12);
}

/// Windows around every 32-element word and 96-element group edge of a 200-element record.
fn alignment_edge_windows(n: u64) -> Vec<(u64, u64)> {
    let mut edges = vec![
        (0, 1),
        (0, 32),
        (0, 33),
        (31, 1),
        (31, 2),
        (32, 1),
        (33, 63),
        (63, 1),
        (64, 32),
        (95, 2),
        (96, 96),
        (191, 9),
        (192, 8),
        (199, 1),
        (n - 1, 1),
        (0, n),
    ];
    for start in 0..n {
        edges.push((start, (n - start).min(1 + start % 7)));
    }
    edges
}

#[test]
fn kernel_matches_oracle_on_alignment_edges_and_partial_last_group() {
    let mut rng = Rng(0x000e_d9e5);
    // n = 200 with group 96: groups of 96, 96, and a last group holding 8.
    let f = fixture(&mut rng, "edge", &[200], Nesting::new(96, 5, 2, 5));
    let edges = alignment_edge_windows(200);
    for level in MIN_LEVEL..=MAX_LEVEL {
        for &(start, count) in &edges {
            let (_, got, status) = run_kernel(&f, level, start, count);
            assert_eq!(status, 0);
            let want = oracle(&f.archive, &f.record, level, start as usize, count as usize).unwrap();
            assert_bits_eq(&got, &want, &format!("L{level} start{start} count{count}"));
        }
    }
}

#[test]
fn multi_block_ranges_cross_block_boundaries_exactly() {
    let mut rng = Rng(0xb10c_b10c);
    let n = 5 * u64::from(BLOCK_THREADS) + 77;
    let f = fixture(&mut rng, "blocks", &[n], Nesting::new(64, 4, 2, 4));
    for level in [2u8, 3, 4] {
        for (start, count) in [(0u64, n), (13, n - 13), (255, 258), (256, 256), (511, 3)] {
            let (plan, got, status) = run_kernel(&f, level, start, count);
            assert_eq!(status, 0);
            assert_eq!(plan.grid_blocks(), decode_grid(count as u32));
            let want = oracle(&f.archive, &f.record, level, start as usize, count as usize).unwrap();
            assert_bits_eq(&got, &want, &format!("L{level} {start}+{count}"));
        }
    }
}

#[test]
fn overlay_selected_levels_decode_from_their_own_archive() {
    let mut rng = Rng(0x0e71_a7e5);
    // Base stores 2 planes (dial 2..=2); overlay re-encodes the same tensor
    // at 4 planes (dial 3..=4). A loader picks (archive, level) per tensor.
    let base = fixture(&mut rng, "w", &[777], Nesting::new(32, 2, 2, 2));
    let overlay = fixture(&mut rng, "w", &[777], Nesting::new(32, 4, 3, 4));
    let (_, base_out, s0) = run_kernel(&base, 2, 100, 400);
    assert_eq!(s0, 0);
    assert_bits_eq(&base_out, &oracle(&base.archive, &base.record, 2, 100, 400).unwrap(), "base L2");
    for level in [3u8, 4] {
        let (_, out, status) = run_kernel(&overlay, level, 100, 400);
        assert_eq!(status, 0);
        assert_bits_eq(
            &out,
            &oracle(&overlay.archive, &overlay.record, level, 100, 400).unwrap(),
            &format!("overlay L{level}"),
        );
    }
    // The same level request means different things per archive's dial.
    assert!(plan_window(&base.record, 3, 0, 8).is_err());
    assert!(plan_window(&overlay.record, 2, 0, 8).is_err());
    assert!(plan_window(&overlay.record, 5, 0, 8).is_err());
}

fn assert_levels_outside_the_dial_are_refused(f: &Fixture) {
    for level in [0u8, 1, 6, 8, 16, 255] {
        assert_eq!(
            plan_window(&f.record, level, 0, 8).unwrap_err(),
            KernelModelError::Rejected("KAR GPU level must be 2..=5")
        );
    }
    // Inside 2..=5 but below the certified dial.
    assert!(plan_window(&f.record, 2, 0, 8).is_err());
    // Above the planes physically stored (dial lies about max: invalid record).
    let mut lying = f.record.clone();
    lying.planes_max = 5;
    assert!(plan_window(&lying, 5, 0, 8).is_err());
}

fn assert_levels_above_the_stored_planes_and_nesting_are_refused(rng: &mut Rng) {
    // A well-formed record whose dial allows 5 but stores only 4 is impossible;
    // a stored-4 record asked for 5 is rejected before the dial check.
    let mut four = fixture(rng, "t", &[100], Nesting::new(32, 4, 2, 4));
    assert_eq!(
        plan_window(&four.record, 5, 0, 8).unwrap_err(),
        KernelModelError::Rejected("KAR level exceeds the planes stored in the record")
    );
    four.record.nesting = 1;
    assert_eq!(
        plan_window(&four.record, 3, 0, 8).unwrap_err(),
        KernelModelError::Rejected("KAR GPU decode supports top-down nesting only")
    );
}

#[test]
fn level_bounds_dial_and_stored_planes_are_enforced() {
    let mut rng = Rng(7);
    let f = fixture(&mut rng, "t", &[100], Nesting::new(32, 4, 3, 4));
    assert_levels_outside_the_dial_are_refused(&f);
    assert_levels_above_the_stored_planes_and_nesting_are_refused(&mut rng);
    for level in 2..=4 {
        assert!(plan_window(&f.record, level.max(3), 0, 8).is_ok());
    }
}

#[test]
fn range_bounds_are_enforced_without_overflow() {
    let mut rng = Rng(8);
    let f = fixture(&mut rng, "t", &[100], Nesting::new(32, 3, 2, 3));
    assert!(plan_window(&f.record, 2, 0, 100).is_ok());
    assert!(plan_window(&f.record, 2, 99, 1).is_ok());
    for (start, count) in [
        (0u64, 0u64),
        (0, 101),
        (100, 1),
        (99, 2),
        (u64::MAX, 1),
        (1, u64::MAX),
        (u64::MAX - 3, 8),
        (0, MAX_RANGE_ELEMENTS + 1),
    ] {
        assert!(plan_window(&f.record, 2, start, count).is_err(), "{start}+{count}");
    }
}

/// Synthetic metadata-only record: layout validates, no payload needed.
fn metadata_only_record(n: u64) -> KarNestedRecord {
    let scales_bytes = n / 32 * 2;
    let books_offset = round16(SECTION_OFFSET + scales_bytes);
    let books_bytes = (1u64 << 4) - 4;
    let planes_offset = round16(books_offset + books_bytes);
    let stride = round16(n / 32 * 4);
    KarNestedRecord {
        name: "big".into(),
        dimensions: vec![n],
        n_elements: n,
        n_padded: n,
        group: 32,
        planes_stored: 2,
        planes_min: 2,
        planes_max: 2,
        nesting: 0,
        section_offset: SECTION_OFFSET,
        section_bytes: planes_offset - SECTION_OFFSET + 2 * stride,
        scales_offset: SECTION_OFFSET,
        scales_bytes,
        books_offset,
        books_bytes,
        planes_offset,
        plane_stride_bytes: stride as u32,
    }
}

#[test]
fn oversize_count_is_rejected_even_when_the_tensor_is_larger() {
    let mut rng = Rng(9);
    let n = MAX_RANGE_ELEMENTS + 4096;
    let f = Fixture { archive: Vec::new(), n_padded: n as usize, record: metadata_only_record(n) };
    let _ = (&mut rng, f.n_padded);
    f.record.validate().unwrap();
    assert!(plan_window(&f.record, 2, 0, MAX_RANGE_ELEMENTS).is_ok());
    assert!(plan_window(&f.record, 2, 0, MAX_RANGE_ELEMENTS + 1).is_err());
    // Far offsets of a >4G-element tensor stay in 64-bit until head values.
    let plan = plan_window(&f.record, 2, MAX_RANGE_ELEMENTS - 100, 100).unwrap();
    assert_eq!(plan.params.head32, ((MAX_RANGE_ELEMENTS - 100) % 32) as u32);
}

/// Every staged range lies inside the record's section and the image, and inside the packet; no two overlap.
fn assert_plan_ranges_are_bounded_aligned_and_disjoint(f: &Fixture, plan: &WindowPlan) {
    let r = &f.record;
    let section_end = r.section_offset + r.section_bytes;
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for range in plan.ranges() {
        // Source lies inside this record's section and inside the image.
        assert!(range.archive_offset >= r.section_offset);
        assert!(range.archive_offset + range.len <= section_end);
        assert!(range.archive_offset + range.len <= f.archive.len() as u64);
        // Destination lies inside the packet; regions are 16-byte aligned.
        assert!(range.packet_offset + range.len <= plan.packet_bytes());
        assert_eq!(range.packet_offset % 16, 0);
        spans.push((range.packet_offset, range.packet_offset + range.len));
    }
    spans.sort_unstable();
    assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "overlap");
}

/// Only what the range touches is staged.
fn assert_plan_stages_only_the_touched_words_and_groups(plan: &WindowPlan, level: u8, group: u32, span: (u64, u64)) {
    let (start, count) = span;
    let words = (start + count).div_ceil(32) - start / 32;
    let groups = (start + count).div_ceil(u64::from(group)) - start / u64::from(group);
    assert_eq!(plan.params.window_words as u64, words);
    assert_eq!(plan.params.window_groups as u64, groups);
    assert_eq!(plan.staged_source_bytes(), (1u64 << level) * 2 + groups * 2 + u64::from(level) * words * 4);
}

#[test]
fn plan_ranges_are_in_bounds_aligned_disjoint_and_minimal() {
    let mut rng = Rng(0x91a7);
    for level in MIN_LEVEL..=MAX_LEVEL {
        for _ in 0..80 {
            let group = [32u32, 64, 96, 256][rng.below(4) as usize];
            let n = rng.range(1, 4000);
            let f = fixture(&mut rng, "t", &[n], Nesting::new(group, level, 2, level));
            let start = rng.below(n);
            let count = rng.range(1, n - start);
            let plan = plan_window(&f.record, level, start, count).unwrap();
            assert_plan_ranges_are_bounded_aligned_and_disjoint(&f, &plan);
            assert_eq!(plan.planes.len(), usize::from(level));
            assert!(decode_params_valid(&plan.params));
            assert_plan_stages_only_the_touched_words_and_groups(&plan, level, group, (start, count));
        }
    }
}
