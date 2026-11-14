//! Tests of `tests` by topic: hit_add_scans_the_cpu_and_gpu_hits_of_the_group,
//! batched_combine_is_one_launch_with_the_token_on_grid_y,
//! per_row_combine_is_native_combine_per_token_or_the_legacy_kernel,
//! plan_word_stays_inside_the_plan_span_and_the_two_groups.

use super::{
    A, Error, LayoutMap, MoeKnobs, OriginalVerifyGeometry, assert_abi, at, map, plan_combine, plan_hit_add, plan_word,
    rows, test_geometry,
};

// ---- hit add, combine ----------------------------------------------------------------------

#[test]
fn hit_add_scans_the_cpu_and_gpu_hits_of_the_group() {
    let m = map();
    let g = test_geometry();
    let l = plan_hit_add(&m, &g, rows(3, 5, 1)).unwrap();
    assert_eq!(l.len(), 1);
    assert!(l[0].entry.ends_with("add_hits_kernelEPfPKfPKiS6_i"));
    // grid (min(ceil(2560/256), 8) = 8, cap = 20), 256 threads
    assert_eq!((l[0].grid, l[0].block), ([8, 20, 1], [256, 1, 1]));
    let plan = |word: usize| at(&m, "plan", (664 + word) * 4);
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(&m, "parts", 3 * 10 * 2560 * 4)),
            A::P(at(&m, "hit_out", 3 * 10 * 2560 * 4)),
            A::P(plan(85)),
            A::P(plan(1)),
            A::I32(2560)
        ]
    );
    assert_abi(&l);
    assert_eq!(plan_hit_add(&m, &g, rows(0, 1, 0)).unwrap()[0].grid, [8, 10, 1]);
}

#[test]
fn batched_combine_is_one_launch_with_the_token_on_grid_y() {
    let m = map();
    let g = test_geometry();
    let l = plan_combine(&m, &g, &MoeKnobs::mode17(), rows(0, 8, 0), true).unwrap();
    assert_eq!(l.len(), 1);
    assert_eq!((l[0].entry, l[0].grid, l[0].block), ("mtp_full_combine", [10, 8, 1], [256, 1, 1]));
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(&m, "parts", 0)),
            A::P(at(&m, "w", 0)),
            A::P(at(&m, "shared", 0)),
            A::P(at(&m, "bo", 0)),
            A::I64(2560),
            A::I32(10)
        ]
    );
    assert_abi(&l);
    let b = plan_combine(&m, &g, &MoeKnobs::mode17(), rows(4, 7, 1), true).unwrap();
    assert_eq!(b[0].grid, [10, 3, 1]);
    assert_eq!(b[0].args[0], A::P(at(&m, "parts", 4 * 10 * 2560 * 4)));
    assert_eq!(b[0].args[1], A::P(at(&m, "w", 4 * 10 * 4)));
    assert_eq!(b[0].args[2], A::P(at(&m, "shared", 4 * 2560 * 4)));
    assert_eq!(b[0].args[3], A::P(at(&m, "bo", 4 * 2560 * 4)));
}

/// The native per-token combine of rows 1..3 (the second launch is row 2's), and a single-row window.
fn assert_native_per_row_combine(m: &LayoutMap, g: &OriginalVerifyGeometry) {
    let l = plan_combine(m, g, &MoeKnobs::mode17(), rows(1, 3, 0), false).unwrap();
    assert_eq!(l.len(), 2);
    assert_eq!((l[1].grid, l[1].block), ([10, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[1].args,
        vec![
            A::P(at(m, "parts", 2 * 10 * 2560 * 4)),
            A::P(at(m, "w", 2 * 10 * 4)),
            A::P(at(m, "shared", 2 * 2560 * 4)),
            A::P(at(m, "bo", 2 * 2560 * 4)),
            A::I64(2560),
            A::I32(10)
        ]
    );
    assert_abi(&l);
    // a single-row window is never batched, even with native combine on
    let one = plan_combine(m, g, &MoeKnobs::mode17(), rows(0, 1, 0), false).unwrap();
    assert_eq!((one[0].entry, one[0].grid), ("mtp_full_combine", [10, 1, 1]));
}

#[test]
fn per_row_combine_is_native_combine_per_token_or_the_legacy_kernel() {
    let m = map();
    let g = test_geometry();
    assert_native_per_row_combine(&m, &g);
    // moe_combine<<<ceil(N/128), 128>>>(parts, w, shared, y, N, K, has_shared = 1)
    let mut legacy = MoeKnobs::mode17();
    legacy.native_combine = false;
    let l = plan_combine(&m, &g, &legacy, rows(0, 2, 0), false).unwrap();
    assert_eq!(l.len(), 2);
    assert!(l[0].entry.ends_with("moe_combine_kernelEPKfS3_S3_Pfiii"));
    assert_eq!((l[0].grid, l[0].block), ([20, 1, 1], [128, 1, 1]));
    assert_eq!(l[1].args[4..], [A::I32(2560), A::I32(10), A::I32(1)]);
    assert_abi(&l);
    assert_eq!(plan_combine(&m, &g, &legacy, rows(0, 2, 0), true).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(plan_combine(&m, &g, &MoeKnobs::mode17(), rows(0, 1, 0), true).unwrap_err(), Error::InvalidQwenShape);
}

#[test]
fn plan_word_stays_inside_the_plan_span_and_the_two_groups() {
    let m = map();
    let g = test_geometry();
    assert_eq!(plan_word(&m, &g, 0, 0).unwrap(), at(&m, "plan", 0));
    assert_eq!(plan_word(&m, &g, 1, 647).unwrap(), at(&m, "plan", (664 + 647) * 4));
    assert!(plan_word(&m, &g, 0, 648).is_err());
    assert!(plan_word(&m, &g, 2, 0).is_err());
}
