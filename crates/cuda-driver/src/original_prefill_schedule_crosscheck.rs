//! Linux-side agreement tests between the pure `original_prefill_schedule` model and the driver owners that carry the
//! same Original rules (`PrefillLayoutOptions::original_ring_slots`, `OriginalStreamAllOptions::eligible`).
//! (The pure model itself is host-tested on any platform by oracle/run_forward_leaves_host_tests.sh.)
use crate::OriginalStreamAllOptions;
use crate::original_prefill_layout::{PrefillKvStage, PrefillLayoutOptions};
use crate::original_prefill_schedule::{RingPolicy, STAGE, ring_slots};

fn options(capacity: usize, pinned_share: f64, ring_override: Option<usize>) -> PrefillLayoutOptions {
    PrefillLayoutOptions {
        model: crate::FLASH_NEXT.geometry.dims(),
        capacity,
        n_expert: 512,
        qsa_heads: 24,
        qsa_selection: 2051,
        qsa_max_blocks: 512,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: 1,
        mmq_down_max: 1,
        max_expert_blob: 1,
        pinned_share,
        stream_all_min: 1024,
        ring_override,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::None,
        kv_stage_own: false,
    }
}

#[test]
fn layout_ring_slots_agree_with_the_original_rule() {
    for capacity in [256usize, 1023, 1024, 4096, 8192] {
        for share in [0.0, 0.5, 0.89, 0.9, 1.0] {
            for over in [None, Some(16usize), Some(96), Some(200), Some(512), Some(4000)] {
                let layout = options(capacity, share, over).original_ring_slots().unwrap();
                let model = ring_slots(
                    capacity,
                    &RingPolicy {
                        env_ring: over.map(|v| v as i64),
                        ring_override: 0,
                        pinned_share: share,
                        stream_all_min: 1024,
                    },
                );
                assert_eq!(layout, model, "capacity {capacity} share {share} override {over:?}");
            }
        }
    }
    // an explicit routed-only ring (LELEKA_PREFILL_RING=8) is honoured for any chunk size
    assert_eq!(options(8192, 1.0, Some(STAGE)).original_ring_slots().unwrap(), STAGE);
}

#[test]
fn stream_all_eligibility_agrees_with_the_model() {
    let options = OriginalStreamAllOptions { minimum_rows: 1024, issuer: true };
    for rows in [1usize, 1023, 1024, 8192] {
        for ring in [8usize, 16, 384] {
            assert_eq!(options.eligible(rows, ring), ring > STAGE && rows >= 1024, "rows {rows} ring {ring}");
        }
    }
}
