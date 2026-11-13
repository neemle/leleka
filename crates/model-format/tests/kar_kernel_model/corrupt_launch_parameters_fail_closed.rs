//! Tests of mod by topic (moved out of the test file by STRA-338):
//! corrupt_launch_parameters_fail_closed_before_any_write,
//! nonfinite_scales_and_books_flag_exactly_when_the_oracle_rejects,
//! rows_and_experts_decode_like_flat_ranges_for_unaligned_row_lengths,
//! multiply_model_is_exact_for_integer_data_and_close_to_f64_otherwise ....

use super::{
    DecodeParams, Fixture, KarNestedRecord, MAX_LEVEL, MAX_RANGE_ELEMENTS, MAX_TOKENS, MIN_LEVEL, MultiplyDims,
    Nesting, Rng, STATUS_BAD_ARGUMENT, STATUS_NONFINITE_INPUT, STATUS_NONFINITE_OUTPUT, assert_bits_eq, expert_rows,
    fixture, kernel_decode, kernel_multiply, oracle, plan_rows, plan_window, run_kernel, stage_packet,
};

fn corrupt_mutations(good: DecodeParams) -> Vec<(&'static str, DecodeParams)> {
    vec![
        ("level 1", DecodeParams { level: 1, ..good }),
        ("level 6", DecodeParams { level: 6, ..good }),
        ("level above staged", DecodeParams { staged_planes: 2, ..good }),
        ("count 0", DecodeParams { count: 0, ..good }),
        ("count too big", DecodeParams { count: (MAX_RANGE_ELEMENTS + 1) as u32, ..good }),
        ("group 0", DecodeParams { group: 0, ..good }),
        ("group 33", DecodeParams { group: 33, ..good }),
        ("head32 32", DecodeParams { head32: 32, ..good }),
        ("head_group", DecodeParams { head_group: good.group, ..good }),
        ("too few words", DecodeParams { window_words: good.window_words - 1, ..good }),
        ("too few groups", DecodeParams { window_groups: good.window_groups - 1, ..good }),
        ("stride < words", DecodeParams { plane_stride_words: 4, ..good }),
        ("misaligned planes", DecodeParams { planes_offset: good.planes_offset + 2, ..good }),
        ("packet too small", DecodeParams { packet_bytes: good.packet_bytes - 4, ..good }),
        ("scales outside", DecodeParams { scales_offset: good.packet_bytes, ..good }),
    ]
}

fn assert_mutation_fails_closed(name: &str, bad: &DecodeParams, good: &DecodeParams, packet: &[u8]) {
    let mut out = vec![f32::from_bits(0xdead_beef); good.count.max(1) as usize + 8];
    let before = out.clone();
    let short_packet = &packet[..(bad.packet_bytes.min(good.packet_bytes)) as usize];
    let status = kernel_decode(bad, short_packet, &mut out);
    assert_eq!(status, STATUS_BAD_ARGUMENT, "{name}");
    assert_eq!(
        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{name} wrote output"
    );
}

#[test]
fn corrupt_launch_parameters_fail_closed_before_any_write() {
    let mut rng = Rng(0xbad);
    let f = fixture(&mut rng, "t", &[500], Nesting::new(64, 3, 2, 3));
    let plan = plan_window(&f.record, 3, 37, 301).unwrap();
    let packet = stage_packet(&plan, &f.archive).unwrap();
    let good = plan.params;
    for (name, bad) in corrupt_mutations(good) {
        assert_mutation_fails_closed(name, &bad, &good, &packet);
    }
    // The unmodified parameters pass.
    let mut out = vec![0f32; good.count as usize];
    assert_eq!(kernel_decode(&good, &packet, &mut out), 0);
}

fn assert_ranges_avoiding_the_poisoned_group_are_clean(f: &Fixture, r: &KarNestedRecord) {
    for (start, count) in [(0u64, 160u64), (192, 64), (100, 60)] {
        let (_, out, status) = run_kernel(f, 3, start, count);
        assert_eq!(status, 0, "{start}+{count}");
        let want = oracle(&f.archive, r, 3, start as usize, count as usize).unwrap();
        assert_bits_eq(&out, &want, "clean range");
    }
}

fn assert_ranges_touching_the_poisoned_group_are_flagged(f: &Fixture, r: &KarNestedRecord) {
    for (start, count) in [(160u64, 32u64), (159, 2), (0, 256), (191, 1)] {
        let (_, out, status) = run_kernel(f, 3, start, count);
        assert_eq!(status, STATUS_NONFINITE_INPUT, "{start}+{count}");
        assert!(oracle(&f.archive, r, 3, start as usize, count as usize).is_err());
        assert!(out.iter().any(|v| v.is_nan()));
    }
}

fn assert_nan_book_flags_only_its_own_level(rng: &mut Rng) {
    let mut g = fixture(rng, "t", &[256], Nesting::new(32, 3, 2, 3));
    let gr = g.record.clone();
    let at = gr.books_offset as usize; // first entry of the level-1 table
    let level2 = gr.books_offset as usize + 2 * 2; // first entry of level-2 table
    g.archive[level2..level2 + 2].copy_from_slice(&0x7e01u16.to_le_bytes());
    let _ = at;
    let (_, _, status) = run_kernel(&g, 2, 0, 8);
    assert_eq!(status, STATUS_NONFINITE_INPUT);
    assert!(oracle(&g.archive, &gr, 2, 0, 8).is_err());
    let (_, out, status) = run_kernel(&g, 3, 0, 8);
    assert_eq!(status, 0);
    assert_bits_eq(&out, &oracle(&g.archive, &gr, 3, 0, 8).unwrap(), "L3 clean");
}

#[test]
fn nonfinite_scales_and_books_flag_exactly_when_the_oracle_rejects() {
    let mut rng = Rng(0xf1f1);
    let mut f = fixture(&mut rng, "t", &[256], Nesting::new(32, 3, 2, 3));
    let r = f.record.clone();
    // Poison group 5 (elements 160..192) with an Inf scale.
    let at = (r.scales_offset + 5 * 2) as usize;
    f.archive[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
    // Ranges avoiding group 5 are clean and match the oracle.
    assert_ranges_avoiding_the_poisoned_group_are_clean(&f, &r);
    // Any range touching group 5 is flagged, and the oracle errors too.
    assert_ranges_touching_the_poisoned_group_are_flagged(&f, &r);
    // A NaN in the level-2 table flags a level-2 decode of any range, but a
    // level-3 decode (different table) is unaffected.
    assert_nan_book_flags_only_its_own_level(&mut rng);
}

#[test]
fn rows_and_experts_decode_like_flat_ranges_for_unaligned_row_lengths() {
    let mut rng = Rng(0xe4e4);
    // [cols=20, rows=7, experts=5]: rows are not word aligned.
    let f = fixture(&mut rng, "experts", &[20, 7, 5], Nesting::new(32, 5, 2, 5));
    for level in MIN_LEVEL..=MAX_LEVEL {
        for expert in 0..5u64 {
            let (first_row, rows) = expert_rows(&f.record, expert).unwrap();
            assert_eq!((first_row, rows), (expert * 7, 7));
            let plan = plan_rows(&f.record, level, first_row, rows).unwrap();
            assert_eq!((plan.columns, plan.rows), (20, 7));
            let packet = stage_packet(&plan.window, &f.archive).unwrap();
            let mut out = vec![0f32; 140];
            assert_eq!(kernel_decode(&plan.window.params, &packet, &mut out), 0);
            let want = oracle(&f.archive, &f.record, level, (expert * 140) as usize, 140).unwrap();
            assert_bits_eq(&out, &want, &format!("L{level} expert {expert}"));
        }
    }
    assert!(expert_rows(&f.record, 5).is_err());
    assert!(plan_rows(&f.record, 2, 34, 2).is_err()); // rows 34,35 -> 35 rows total
    assert!(plan_rows(&f.record, 2, 0, 0).is_err());
    assert!(plan_rows(&f.record, 2, u64::MAX, 2).is_err());
    let two_d = fixture(&mut rng, "m", &[20, 7], Nesting::new(32, 2, 2, 2));
    assert!(expert_rows(&two_d.record, 0).is_err());
}

fn assert_integer_multiply_is_exact() {
    // Exactly representable small integers: any summation order is exact.
    let (cols, rows, tokens) = (700u32, 5u32, 3u32);
    let weights: Vec<f32> = (0..cols * rows).map(|i| (i % 7) as f32 - 3.0).collect();
    let input: Vec<f32> = (0..cols * tokens).map(|i| (i % 5) as f32 - 2.0).collect();
    let mut out = vec![0f32; (rows * tokens) as usize];
    assert_eq!(kernel_multiply(&weights, &input, MultiplyDims::new(cols, rows, tokens), &mut out), 0);
    for t in 0..tokens as usize {
        for r in 0..rows as usize {
            let exact: i64 = (0..cols as usize)
                .map(|c| (weights[r * cols as usize + c] as i64) * (input[t * cols as usize + c] as i64))
                .sum();
            assert_eq!(out[t * rows as usize + r], exact as f32);
        }
    }
}

fn assert_float_multiply_is_close_to_f64() {
    // Non-integer data: tolerance against an f64 reference (documented bound:
    // 256-lane tree of binary32 sums stays within cols * 2^-24 relative to
    // the L1 mass; this is a sanity bound, not a parity claim).
    let mut rng = Rng(0x77);
    let (cols, rows) = (1000u32, 4u32);
    let w: Vec<f32> = (0..cols * rows).map(|_| (rng.below(2001) as f32 - 1000.0) / 640.0).collect();
    let x: Vec<f32> = (0..cols).map(|_| (rng.below(2001) as f32 - 1000.0) / 512.0).collect();
    let mut y = vec![0f32; rows as usize];
    assert_eq!(kernel_multiply(&w, &x, MultiplyDims::new(cols, rows, 1), &mut y), 0);
    for r in 0..rows as usize {
        let (mut reference, mut mass) = (0f64, 0f64);
        for c in 0..cols as usize {
            let term = f64::from(w[r * cols as usize + c]) * f64::from(x[c]);
            reference += term;
            mass += term.abs();
        }
        assert!((f64::from(y[r]) - reference).abs() <= mass * f64::from(cols) * 2f64.powi(-24));
    }
}

#[test]
fn multiply_model_is_exact_for_integer_data_and_close_to_f64_otherwise() {
    assert_integer_multiply_is_exact();
    assert_float_multiply_is_close_to_f64();
}

#[test]
fn multiply_model_order_is_lane_strided_then_fixed_tree() {
    let big = 16_777_216.0f32; // 2^24: spacing above it is 2
    // Lanes 0,1,2 hold 2^24, 2, 1. Tree: (p0 + p2) + p1 = (2^24 + 1 -> 2^24) + 2.
    // Left-to-right over lanes would give (2^24 + 2) + 1 -> 2^24 + 4.
    let mut out = [0f32];
    assert_eq!(kernel_multiply(&[big, 2.0, 1.0], &[1f32; 3], MultiplyDims::new(3, 1, 1), &mut out), 0);
    assert_eq!(out[0], big + 2.0);
    // Columns stride by 256 within a lane: lane 0 sums columns 0, 256, 512 in
    // order, so 2^24 absorbs the two trailing 1.0 terms one at a time.
    let mut weights = vec![0f32; 513];
    weights[0] = big;
    weights[256] = 1.0;
    weights[512] = 1.0;
    let mut out = [0f32];
    assert_eq!(kernel_multiply(&weights, &vec![1f32; 513], MultiplyDims::new(513, 1, 1), &mut out), 0);
    assert_eq!(out[0], big);
}

#[test]
fn multiply_model_flags_nonfinite_and_bad_shapes() {
    let mut out = [0f32; 2];
    let weights = [f32::NAN, 1.0, 1.0, 1.0];
    let input = [1.0, 1.0];
    assert_eq!(kernel_multiply(&weights, &input, MultiplyDims::new(2, 2, 1), &mut out), STATUS_NONFINITE_OUTPUT);
    for (cols, rows, tokens) in [(0, 2, 1), (2, 0, 1), (2, 2, 0), (2, 2, MAX_TOKENS + 1)] {
        assert_eq!(
            kernel_multiply(&weights, &input, MultiplyDims::new(cols, rows, tokens), &mut out),
            STATUS_BAD_ARGUMENT
        );
    }
    // Buffers shorter than the declared geometry are refused, not read.
    assert_eq!(kernel_multiply(&weights[..3], &input, MultiplyDims::new(2, 2, 1), &mut out), STATUS_BAD_ARGUMENT);
}

#[test]
fn decode_then_multiply_matches_oracle_decode_then_multiply() {
    let mut rng = Rng(0xd0d0);
    let f = fixture(&mut rng, "ffn", &[48, 10, 3], Nesting::new(32, 4, 2, 4));
    let x: Vec<f32> = (0..48 * 2).map(|_| (rng.below(65) as f32 - 32.0) / 16.0).collect();
    for level in [2u8, 3, 4] {
        let (first, rows) = expert_rows(&f.record, 2).unwrap();
        let plan = plan_rows(&f.record, level, first, rows).unwrap();
        let packet = stage_packet(&plan.window, &f.archive).unwrap();
        let mut weights = vec![0f32; 480];
        assert_eq!(kernel_decode(&plan.window.params, &packet, &mut weights), 0);
        let mut got = vec![0f32; 20];
        assert_eq!(kernel_multiply(&weights, &x, MultiplyDims::new(48, 10, 2), &mut got), 0);
        let oracle_weights = oracle(&f.archive, &f.record, level, 2 * 480, 480).unwrap();
        let mut want = vec![0f32; 20];
        kernel_multiply(&oracle_weights, &x, MultiplyDims::new(48, 10, 2), &mut want);
        assert_bits_eq(&got, &want, &format!("L{level}"));
    }
}
