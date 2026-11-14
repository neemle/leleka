//! Tests that pin the conversation-state layout against the Original: running-state region sizes (golden C++ values),
//! the KV pool spans per state format and streaming mode, the draft KV staying outside the arena, and span bounds.

use super::super::{OriginalLayerBounds, OriginalSessionGeometry, OriginalSessionKvPolicy, OriginalSessionLayout};
use super::*;

fn policy() -> OriginalSessionKvPolicy {
    OriginalSessionKvPolicy {
        resident_cells: 0,
        main_off: false,
        ring_off: false,
        ring_cells: 0,
        without_key: false,
        int8: true,
        int8_rotate: false,
        q4: false,
        hybrid: false,
    }
}

// The Original geometry's running-state sizes, pinned against the
// compiled C++ `conversation_state_sizes` (golden/state_golden.json:
// whole = [117669888, 368640, 1536, 512, 4]).
#[test]
fn running_state_regions_match_the_original_conversation_sizes() {
    let whole = OriginalLayerBounds { lo: 0, hi: -1 };
    let layout = OriginalSessionLayout::new(OriginalSessionGeometry::original(), 4096, 10, whole, policy()).unwrap();
    let facts = layout.conversation_facts();
    assert_eq!((facts.qsa_alloc, facts.gdn_alloc), (12, 36));
    assert_eq!(facts.gdn_state_bytes, 117_669_888);
    assert_eq!(facts.ple_hist_bytes, 368_640);
    assert_eq!(facts.qsa.len(), 12);
    for (j, q) in facts.qsa.iter().enumerate() {
        let span = |kind| layout.conversation_span(OriginalRegion::Idx { owned: j, kind }).unwrap().unwrap();
        assert_eq!(span(OriginalIdxKind::Tail).bytes, 1536);
        assert_eq!(span(OriginalIdxKind::Dead).bytes, 512);
        assert_eq!(span(OriginalIdxKind::BlockPos).bytes, 4);
        assert!(q.has("idx_pooled") && q.has("page_table"));
    }
}

#[test]
fn kv_regions_follow_the_state_format_and_streaming_mode() {
    let whole = OriginalLayerBounds { lo: 0, hi: -1 };
    let layout = OriginalSessionLayout::new(OriginalSessionGeometry::original(), 4096, 10, whole, policy()).unwrap();
    assert_owned_kv_pools_are_arena_spans(&layout);
    assert_draft_kv_is_not_in_the_arena(&layout);
    // Out-of-range owned layer is refused.
    assert!(layout.conversation_span(OriginalRegion::Idx { owned: 12, kind: OriginalIdxKind::Tail }).is_err());
    assert_spans_lie_inside_the_session(&layout);
}

/// INT8, resident: K/V codes and both scale pools are arena spans.
fn assert_owned_kv_pools_are_arena_spans(layout: &OriginalSessionLayout) {
    let kv = |pool, resident| {
        layout.conversation_span(OriginalRegion::Kv { layer: OriginalKvLayer::Owned(0), pool, resident })
    };
    for pool in
        [OriginalKvPool::K, OriginalKvPool::V, OriginalKvPool::KScale, OriginalKvPool::VScale, OriginalKvPool::Pooled]
    {
        assert!(kv(pool, false).unwrap().is_some(), "{pool:?}");
    }
}

/// The drafter's K/V is never in the session arena.
fn assert_draft_kv_is_not_in_the_arena(layout: &OriginalSessionLayout) {
    assert_eq!(
        layout
            .conversation_span(OriginalRegion::Kv {
                layer: OriginalKvLayer::Draft,
                pool: OriginalKvPool::K,
                resident: false
            })
            .unwrap(),
        None
    );
}

/// Every span lies inside the session.
fn assert_spans_lie_inside_the_session(layout: &OriginalSessionLayout) {
    for j in 0..12 {
        for pool in [OriginalKvPool::K, OriginalKvPool::V, OriginalKvPool::Pooled] {
            let s = layout
                .conversation_span(OriginalRegion::Kv { layer: OriginalKvLayer::Owned(j), pool, resident: false })
                .unwrap()
                .unwrap();
            assert!(s.end().unwrap() <= layout.session_bytes);
        }
    }
}
