//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn kv() -> OriginalMtpKvStartup {
    OriginalMtpKvStartup {
        resident_cells: 20480,
        ring_off: false,
        main_off: false,
        int8: true,
        hybrid: false,
        q4: false,
        int8_rotated: false,
    }
}
fn capture() -> OriginalMtpCapture {
    OriginalMtpCapture {
        device: 0,
        n_expert: 512,
        top_k: 10,
        max_cells: 262_144,
        max_t: 4,
        window: 32_768,
        vocabulary: 248_320,
        kv: kv(),
        coupled_requested: false,
    }
}

/// `StateLayout::new` of mtp_original_ring_state.rs, restated as numbers.
fn ring_state_bytes(max_t: u64, resident: bool) -> u64 {
    let slots = if resident { 262_144 / 4 } else { (32_768 + 4 * max_t + 64).div_ceil(4) };
    let pooled = if resident { 262_144 / 4 + 2 } else { 2 };
    let raw = slots * 4224 + 128 + 65_536 * 4 + 1536 + 512 + pooled * 512 + 16 + 32 + 96;
    raw.div_ceil(16) * 16 + 256
}

#[test]
fn plan_accepts_the_shipped_profile_and_matches_the_retained_ring_layout() {
    for max_t in 1..=8 {
        let plan = OriginalMtpLoadPlan::new(OriginalMtpCapture { max_t, ..capture() }, 116_099_072).unwrap();
        let kv = plan.kv();
        assert_eq!(kv.mode, KvMode::WindowRing);
        assert_eq!(kv.format, KvFormat::Int8 { rotated: false });
        assert_eq!(kv.slots, (32_768 + 4 * max_t + 64).div_ceil(4));
        assert_eq!(kv.pooled_rows, 2);
        assert_eq!(kv.effective_window, 32_768);
        assert_eq!(plan.effective_window(), 32_768);
        assert_eq!(kv.state_device_allocation, ring_state_bytes(max_t, false), "T={max_t}");
        assert_eq!(kv.authoritative_host_allocation, kv.pages * 4 * 1056 + 1024);
        assert_eq!(plan.staging()[0], max_t * 4 + 64);
        assert_eq!(plan.weight_bank().device_bytes, 116_099_072 + 707_788_800);
        // the pinned-host retry plan equals the fully resident retained layout
        let retry = plan.admit_ring(true).unwrap();
        assert_eq!(retry.mode, KvMode::Resident);
        assert_eq!(retry.slots, 65_536);
        assert_eq!(retry.state_device_allocation, ring_state_bytes(max_t, true), "T={max_t}");
        assert_eq!(retry.authoritative_host_allocation, 0);
        assert_eq!(plan.admit_ring(false).unwrap().mode, KvMode::WindowRing);
    }
}

#[test]
fn hybrid_selects_int8_and_whole_q4_is_refused_for_the_retained_owner() {
    let hybrid = OriginalMtpKvStartup { int8: false, hybrid: true, int8_rotated: true, ..kv() };
    let plan = OriginalMtpLoadPlan::new(OriginalMtpCapture { kv: hybrid, ..capture() }, 1).unwrap();
    assert_eq!(plan.kv().format, KvFormat::Int8 { rotated: true });
    for refused in [
        OriginalMtpKvStartup { q4: true, ..kv() },
        OriginalMtpKvStartup { int8: false, hybrid: false, ..kv() },
    ] {
        assert_eq!(
            OriginalMtpLoadPlan::new(OriginalMtpCapture { kv: refused, ..capture() }, 1).unwrap_err(),
            LoaderError::ClosedProfile("draft K/V format")
        );
    }
}

#[test]
fn captures_outside_the_closed_profile_are_refused_with_a_reason() {
    let cases: [(OriginalMtpCapture, LoaderError); 12] = [
        (OriginalMtpCapture { max_t: 0, ..capture() }, LoaderError::MaxTOutOfRange),
        (OriginalMtpCapture { max_t: 9, ..capture() }, LoaderError::MaxTOutOfRange),
        (OriginalMtpCapture { device: -1, ..capture() }, LoaderError::ClosedProfile("device ordinal")),
        (OriginalMtpCapture { n_expert: 256, ..capture() }, LoaderError::ClosedProfile("expert count")),
        (OriginalMtpCapture { top_k: 8, ..capture() }, LoaderError::ClosedProfile("routed expert count")),
        (OriginalMtpCapture { max_cells: 131_072, ..capture() }, LoaderError::ClosedProfile("session cell capacity")),
        (OriginalMtpCapture { window: 0, ..capture() }, LoaderError::ClosedProfile("draft attention window")),
        (OriginalMtpCapture { window: 16_384, ..capture() }, LoaderError::ClosedProfile("draft attention window")),
        (OriginalMtpCapture { vocabulary: 0, ..capture() }, LoaderError::ClosedProfile("vocabulary")),
        (OriginalMtpCapture { vocabulary: 262_145, ..capture() }, LoaderError::ClosedProfile("vocabulary")),
        // resident (no ring: kv streaming off) and streamed-main plans have no retained owner
        (
            OriginalMtpCapture { kv: OriginalMtpKvStartup { ring_off: true, ..kv() }, ..capture() },
            LoaderError::ClosedProfile("draft K/V mode"),
        ),
        (
            OriginalMtpCapture { kv: OriginalMtpKvStartup { resident_cells: 0, ..kv() }, ..capture() },
            LoaderError::ClosedProfile("draft K/V mode"),
        ),
    ];
    for (input, expected) in cases {
        assert_eq!(OriginalMtpLoadPlan::new(input, 1).unwrap_err(), expected, "{input:?}");
        assert!(expected.message().starts_with("mtp: "));
    }
    assert_eq!(LoaderError::MaxTOutOfRange.message(), "mtp: max_t out of range");
}

#[test]
fn bank_plan_counts_expert_chunks_like_the_original_loop() {
    let plan = WeightBankPlan::new(116_099_072, 512).unwrap();
    assert_eq!(plan.expert_device_bytes, 707_788_800);
    assert_eq!(plan.device_bytes, 823_887_872);
    assert_eq!(plan.expert_host_peak, 64 << 20);
    let reads: Vec<_> = plan.expert_reads().collect();
    assert_eq!(reads.len(), 11);
    assert!(reads[..10].iter().all(|r| r.bytes == 64 << 20));
    assert_eq!(reads[10].bytes, 707_788_800 - 10 * (64 << 20));
    assert_eq!(reads.iter().map(|r| r.bytes).sum::<u64>(), 707_788_800);
    assert!(reads.windows(2).all(|w| w[0].offset + w[0].bytes == w[1].offset));
    assert_eq!(WeightBankPlan::new(1, 0).unwrap().expert_reads().count(), 0);
    assert_eq!(WeightBankPlan::new(u64::MAX, 1).unwrap_err(), LoaderError::Overflow);
    assert_eq!(WeightBankPlan::new(0, u64::MAX).unwrap_err(), LoaderError::Overflow);
}

#[test]
fn bind_reserve_is_the_literal_upper_estimate() {
    let plan = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
    let logits = 4 * 248_320 * 4;
    assert_eq!(plan.bind_reserve(None, 1440).unwrap(), logits);
    // a valid subset file adds the gathered rows plus the id list; invalid sizes are ignored
    assert_eq!(plan.bind_reserve(Some(400), 1440).unwrap(), logits + 100 * 1440 + 400);
    for ignored in [0, 3, 6] {
        assert_eq!(plan.bind_reserve(Some(ignored), 1440).unwrap(), logits);
    }
    let coupled = OriginalMtpLoadPlan::new(OriginalMtpCapture { coupled_requested: true, ..capture() }, 1).unwrap();
    assert_eq!(
        coupled.bind_reserve(None, 1440).unwrap(),
        logits + 248_320 * 4 + (4096 + 4) * 4 + 64 * 64 * 8 + 4096
    );
}

#[test]
fn standalone_reserve_matches_the_plan_method_and_checks_its_inputs() {
    let plan = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
    assert_eq!(
        original_mtp_bind_reserve(&capture(), Some(400), 1440).unwrap(),
        plan.bind_reserve(Some(400), 1440).unwrap()
    );
    assert_eq!(
        original_mtp_bind_reserve(&OriginalMtpCapture { vocabulary: 0, ..capture() }, None, 1).unwrap_err(),
        LoaderError::ClosedProfile("vocabulary")
    );
    assert_eq!(
        original_mtp_bind_reserve(&OriginalMtpCapture { max_t: 0, ..capture() }, None, 1).unwrap_err(),
        LoaderError::Geometry
    );
    assert_eq!(OriginalMtpKvStartup::ring_int8(20480), kv());
}

#[test]
fn coupled_setup_plan_follows_setup_coupled() {
    let off = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
    assert!(matches!(off.coupled(None).unwrap(), CoupledPlan::Off));
    let on = OriginalMtpLoadPlan::new(OriginalMtpCapture { coupled_requested: true, ..capture() }, 1).unwrap();
    match on.coupled(None).unwrap() {
        CoupledPlan::Allocate { params, ring, scratch, inverse_map, mapped_params, mapped_history, device_total } => {
            assert_eq!((params, ring, mapped_params, mapped_history), (64, (4096 + 4) * 4, 64, 4096 * 4));
            assert_eq!(scratch, 61 * 64 * 8); // ceil(248320 / 4096) = 61 split lists
            assert_eq!(inverse_map, 0);
            assert_eq!(device_total, params + ring + scratch);
        }
        other => panic!("{other:?}"),
    }
    match on.coupled(Some(1000)).unwrap() {
        CoupledPlan::Allocate { scratch, inverse_map, .. } => {
            assert_eq!(scratch, 64 * 8 / 1); // one split list
            assert_eq!(inverse_map, 248_320 * 4);
        }
        other => panic!("{other:?}"),
    }
    // 65 lists or a zero-width subset: successful argmax fallback, not coupled-ready
    assert!(matches!(
        coupled_plan(true, 4, 262_145, None).unwrap(),
        CoupledPlan::ArgmaxVocabularyTooWide
    ));
    assert!(matches!(coupled_plan(true, 4, 10, Some(0)).unwrap(), CoupledPlan::ArgmaxVocabularyTooWide));
    assert!(matches!(coupled_plan(true, 4, 262_144, None).unwrap(), CoupledPlan::Allocate { .. }));
    assert_eq!(coupled_plan(true, 0, 10, None).unwrap_err(), LoaderError::Geometry);
    assert_eq!(coupled_plan(false, 9, 10, None).unwrap_err(), LoaderError::Geometry);
}

#[test]
fn staging_and_kv_geometry_validation() {
    let s = mapped_staging(4, 24).unwrap();
    assert_eq!(s, [80, 192, 4 * 24 * 8 + 64, 64, 80, 80]);
    assert_eq!(mapped_staging(0, 24).unwrap_err(), LoaderError::Geometry);
    assert_eq!(mapped_staging(4, 0).unwrap_err(), LoaderError::Geometry);
    let base = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
    assert_eq!(base.kv_inputs.plan().unwrap().mode, KvMode::WindowRing);
    for bad in [
        KvInputs { head_dim: 128, ..base.kv_inputs },
        KvInputs { heads: 25, ..base.kv_inputs },
        KvInputs { max_cells: 0, ..base.kv_inputs },
        KvInputs { max_t: 9, ..base.kv_inputs },
        KvInputs { index_dim: 0, ..base.kv_inputs },
    ] {
        assert_eq!(bad.plan().unwrap_err(), LoaderError::Geometry);
    }
    // window 0 with a resident budget streams the main KV, as mtp.cpp does
    let streamed = KvInputs { requested_window: 0, ..base.kv_inputs }.plan().unwrap();
    assert_eq!(streamed.mode, KvMode::Streamed);
    assert_eq!(streamed.slots, 20_480 / 4);
    assert!(streamed.authoritative_host_allocation > 0);
    // overflow stays an error rather than a wrap
    let huge = KvInputs { max_cells: u64::MAX / 2, ..base.kv_inputs };
    assert!(huge.plan().is_err());
    // the orders are documented once each
    assert_eq!(LOAD_ORDER.len(), 11);
    assert_eq!(RELEASE_ORDER.len(), 13);
    assert_eq!(REQUIRED_Q8_NAMES.len(), 9);
}

/// The pure constants above restate the closed owners. This compile-checked
/// test (runs on Linux/CI, not on the macOS harness) pins them to the
/// session geometry and ring window the retained code actually uses.
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[test]
fn closed_profile_constants_match_the_retained_owners() {
    let g = crate::original_session_state::OriginalSessionGeometry::original();
    assert_eq!(g.experts as u64, PROFILE_N_EXPERT);
    assert_eq!(g.heads as u64, PROFILE_HEADS);
    assert_eq!(g.kv_heads as u64, PROFILE_KV_HEADS);
    assert_eq!(g.head_dim as u64, PROFILE_HEAD_DIM);
    assert_eq!(g.index_dim as u64, PROFILE_INDEX_DIM);
    assert_eq!(crate::MTP_ORIGINAL_WINDOW as i64, CLOSED_WINDOW);
    assert_eq!(EXPERT_BLOB_BYTES, 3 * (2560 * 640 * 18 / 64));
}
