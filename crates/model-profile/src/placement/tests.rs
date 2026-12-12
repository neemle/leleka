//! Golden cases of the placement allocation: Qwen4-35B and Flash-Next on 32 GB and 16 GB cards, at 256k and 1M tokens.
use super::*;

/// Qwen4-35B: ten full-attention layers. Per layer the resident window is 34,603,008 + 163,904 bytes; the prompt
/// staging pool and the page tables cost 1,057 + 10 bytes per token; the pinned host copy 1,056 bytes per token per
/// layer. The model trains to 1M tokens.
const QWEN4_KV: KvSpec = KvSpec {
    vram_fixed_bytes: 10 * (34_603_008 + 163_904) + 4,
    vram_bytes_per_token: 1_057 + 10,
    host_bytes_per_token: 10 * 1_056,
    max_tokens: 1 << 20,
};

/// Flash-Next: twelve layers, the same cell, the serving geometry capped at the trained 256k.
const FLASH_KV: KvSpec = KvSpec {
    vram_fixed_bytes: 12 * (34_603_008 + 163_904) + 4,
    vram_bytes_per_token: 1_057 + 12,
    host_bytes_per_token: 12 * 1_056,
    max_tokens: 262_144,
};

/// 40 layers of 256 experts; the IQ1_M layer and the IQ2 layers are smaller than the rest (1.29 MB on average).
fn qwen4_slots() -> Vec<u64> {
    let mut slots = vec![1_321_472u64; 40];
    slots[0] = 1_100_000;
    slots[1] = 850_000;
    slots
}

fn qwen4<'a>(slots: &'a [u64], free_mib: u64, context_tokens: u64) -> Budget<'a> {
    Budget {
        free_mib,
        kv_placed_mib: QWEN4_KV.vram_bytes(262_144).div_ceil(MIB),
        kv: QWEN4_KV,
        context_tokens,
        weights_and_buffers_mib: 3_700,
        layer_slot_bytes: slots,
        experts_per_layer: 256,
        prompt_tail_bytes: 555 << 20,
        staging_bytes: 83 << 20,
        reserve_mib: 1000,
        safety_margin_mib: 512,
    }
}

#[test]
fn a_smaller_launch_context_shrinks_the_kv_and_leaves_more_experts_resident_on_a_16_gib_card() {
    let slots = qwen4_slots();
    // the same card: what the KV session of a context does not take is free, the rest of the placed items is equal
    let at = |context_tokens: u64| {
        let (placed, whole) =
            (QWEN4_KV.vram_bytes(context_tokens).div_ceil(MIB), QWEN4_KV.vram_bytes(262_144).div_ceil(MIB));
        let budget = Budget { kv_placed_mib: placed, ..qwen4(&slots, 8_591 + (whole - placed), context_tokens) };
        allocate(&budget).unwrap()
    };
    let (full, half, quarter) = (at(262_144), at(131_072), at(65_536));
    assert!(half.kv_mib < full.kv_mib && quarter.kv_mib < half.kv_mib);
    assert!(half.experts_resident > full.experts_resident, "{half}");
    assert!(quarter.experts_resident > half.experts_resident, "{quarter}");
    assert_eq!((half.context_tokens, quarter.context_tokens), (131_072, 65_536));
}

#[test]
fn qwen4_on_32_gib_at_256k_keeps_every_expert_resident() {
    let slots = qwen4_slots();
    let allocation = allocate(&qwen4(&slots, 24_378, 262_144)).unwrap();
    assert!(allocation.is_complete(), "{allocation}");
    assert_eq!(allocation.experts_resident, 40 * 256);
    assert_eq!(decide(ExpertResidency::Auto, &allocation), Residency::Computed(10_240));
    // the KV of 256k tokens at int8: 599 MiB in VRAM, 2,640 MiB pinned on the host
    assert_eq!((allocation.kv_mib, allocation.kv_host_mib), (599, 2_640));
    assert!(allocation.left_mib > 0);
}

#[test]
fn qwen4_on_32_gib_at_1m_asks_for_more_than_the_serving_geometry_here_and_is_refused_with_the_largest() {
    let slots = qwen4_slots();
    let capped = KvSpec { max_tokens: 262_144, ..QWEN4_KV };
    let refused = allocate(&Budget { kv: capped, ..qwen4(&slots, 24_378, 1 << 20) }).unwrap_err();
    assert_eq!(refused, ContextTooLarge { requested_tokens: 1 << 20, largest_tokens: 262_144 });
    assert!(refused.to_string().contains("largest context that fits is 262144 tokens"), "{refused}");
}

#[test]
fn qwen4_on_32_gib_at_1m_keeps_every_expert_resident_when_the_geometry_admits_1m() {
    let slots = qwen4_slots();
    let allocation = allocate(&qwen4(&slots, 24_378, 1 << 20)).unwrap();
    assert!(allocation.is_complete(), "{allocation}");
    // 1M tokens: 1.4 GiB of VRAM and 10.3 GiB of pinned host copy, for the record
    assert_eq!((allocation.kv_mib, allocation.kv_host_mib), (1_399, 10_560));
}

#[test]
fn qwen4_on_16_gib_at_256k_keeps_the_kv_and_a_partial_set_of_experts_with_every_layer_sharing() {
    let slots = qwen4_slots();
    let allocation = allocate(&qwen4(&slots, 10_900, 262_144)).unwrap();
    assert!(!allocation.is_complete(), "{allocation}");
    assert!(allocation.experts_resident > 40 * 100 && allocation.experts_resident < 40 * 256, "{allocation}");
    assert_eq!(decide(ExpertResidency::Auto, &allocation), Residency::Computed(allocation.experts_resident));
    assert_eq!(decide(ExpertResidency::All, &allocation), Residency::Refused);
    // the placed experts fit the room that is left after the KV and the working reserve
    let room = (10_900u64 + allocation.kv_mib - 1000 - 512) * MIB - (555 << 20) - (83 << 20) - allocation.kv_mib * MIB;
    assert!(allocation.experts_mib * MIB <= room + MIB, "{allocation}");
    // every layer holds the same number of experts, give or take the round in progress
    let mut per_layer = [0usize; 40];
    for (layer, _) in placement_order(40, 256, allocation.experts_resident) {
        per_layer[usize::from(layer)] += 1;
    }
    assert!(per_layer.iter().max().unwrap() - per_layer.iter().min().unwrap() <= 1);
}

#[test]
fn qwen4_on_16_gib_at_1m_holds_fewer_experts_because_the_bigger_kv_comes_first() {
    let slots = qwen4_slots();
    let at_256k = allocate(&qwen4(&slots, 10_900, 262_144)).unwrap();
    let at_1m = allocate(&qwen4(&slots, 10_900, 1 << 20)).unwrap();
    assert!(at_1m.kv_mib > at_256k.kv_mib);
    assert!(at_1m.experts_resident < at_256k.experts_resident, "{at_1m} / {at_256k}");
    assert!(at_1m.experts_resident > 0);
}

#[test]
fn a_context_whose_kv_alone_does_not_fit_is_refused_naming_the_largest_that_does() {
    let slots = qwen4_slots();
    // 1.5 GiB free: the working reserve (1,000 + 512 + 555 + 83 MiB) leaves no room for the KV
    let none = allocate(&qwen4(&slots, 1_500, 262_144)).unwrap_err();
    assert_eq!(none.largest_tokens, 0);
    // 2.8 GiB free: the largest context that fits is computed from the room, and that context is accepted
    let tight = allocate(&qwen4(&slots, 2_800, 1 << 20)).unwrap_err();
    assert!(tight.largest_tokens > 0 && tight.largest_tokens < 1 << 20, "{tight}");
    let accepted = allocate(&qwen4(&slots, 2_800, tight.largest_tokens)).unwrap();
    assert!(accepted.experts_resident <= 40, "{accepted}");
    assert!(allocate(&qwen4(&slots, 2_800, tight.largest_tokens + 4096)).is_err());
}

#[test]
fn a_card_that_holds_no_expert_after_the_kv_and_the_reserve_leaves_the_operator_in_charge() {
    let slots = qwen4_slots();
    let allocation = allocate(&qwen4(&slots, 2_150, 262_144)).unwrap();
    assert_eq!(allocation.experts_resident, 0, "{allocation}");
    assert_eq!(decide(ExpertResidency::Auto, &allocation), Residency::Operator);
}

#[test]
fn flash_next_on_32_gib_keeps_the_operators_hot_subset_whatever_the_allocation_says() {
    let slots = vec![2_000_000u64; 48];
    let flash = |free_mib| Budget {
        kv: FLASH_KV,
        kv_placed_mib: FLASH_KV.vram_bytes(262_144).div_ceil(MIB),
        experts_per_layer: 512,
        layer_slot_bytes: &slots,
        ..qwen4(&slots, free_mib, 262_144)
    };
    let allocation = allocate(&flash(23_800)).unwrap();
    assert!(!allocation.is_complete(), "a 32 GiB card holds about half of Flash-Next's experts: {allocation}");
    assert_eq!(decide(ExpertResidency::Subset, &allocation), Residency::Operator);
    let huge = allocate(&flash(80_000)).unwrap();
    assert!(huge.is_complete());
    assert_eq!(decide(ExpertResidency::Subset, &huge), Residency::Operator);
}

#[test]
fn the_order_of_a_complete_set_follows_the_file_and_a_partial_set_goes_round_robin() {
    assert_eq!(placement_order(2, 3, 6), [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
    assert_eq!(placement_order(2, 3, 5), [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]);
    assert_eq!(placement_order(2, 3, 99).len(), 6);
    assert!(placement_order(2, 3, 0).is_empty());
}

#[test]
fn the_budget_line_prints_every_figure_and_nothing_wraps() {
    let slots = qwen4_slots();
    let line = allocate(&qwen4(&slots, 24_378, 262_144)).unwrap().to_string();
    let parts = [
        "KV 599 MiB in VRAM (+2640 MiB pinned host) for 262144 tokens, int8",
        "experts resident 10240/10240",
        "free 24378 MiB",
    ];
    for part in parts {
        assert!(line.contains(part), "{part}: {line}");
    }
    let broken = Budget { prompt_tail_bytes: u64::MAX, ..qwen4(&slots, 24_378, 262_144) };
    assert!(allocate(&broken).is_err());
    assert_eq!(allocate(&qwen4(&[], 24_378, 262_144)).unwrap().experts_total, 0);
    assert_eq!(Placement::MIN_CONTEXT_TOKENS, 16_384);
}

/// Qwen4-35B at 256k with every page on the card: ten layers of 65,536 pages (4,224 B), page table and resolver state,
/// and the 277 MB prompt staging pool; the shard with the card's weights is 16.6 GB, 12,512 MiB of it routed experts.
fn qwen4_window(free_mib: u64) -> KvWindowInputs {
    KvWindowInputs {
        free_bytes: free_mib * MIB,
        whole_kv_bytes: 10 * (65_536 * 4_224 + 262_144 + 1_310_784) + 277_086_212,
        model_bytes: 16_613_949_728,
        routed_bytes: 12_512 * MIB,
        working_bytes: 2_149 * MIB,
    }
}

#[test]
fn the_whole_kv_goes_on_the_card_first_when_it_fits_next_to_what_cannot_be_staged() {
    // 32 GB card (31,603 MiB free at open) and a 16 GB card: the whole 2.9 GiB session fits on both
    assert!(qwen4_window(31_603).whole_kv_fits());
    assert!(qwen4_window(15_500).whole_kv_fits());
    assert_eq!(qwen4_window(0).whole_kv_bytes.div_ceil(MIB), 2_920);
    // an 8 GB card keeps the streamed window and the pinned host image
    assert!(!qwen4_window(7_600).whole_kv_fits());
    let edge = qwen4_window(0);
    let needed = (edge.whole_kv_bytes + edge.mandatory_bytes()).div_ceil(MIB);
    assert!(qwen4_window(needed).whole_kv_fits() && !qwen4_window(needed - 1).whole_kv_fits());
}

#[test]
fn a_context_whose_streamed_kv_cannot_fit_is_refused_before_anything_is_placed() {
    // an 8 GB card: 256k fits in the streamed window next to the dense weights and the working reserve
    assert_eq!(qwen4_window(7_600).check_context(&QWEN4_KV, 262_144), Ok(()));
    // past the serving geometry: refused, naming the largest the card holds (capped at the geometry)
    let past = qwen4_window(31_603).check_context(&QWEN4_KV, (1 << 20) + 1).unwrap_err();
    assert_eq!((past.requested_tokens, past.largest_tokens), ((1 << 20) + 1, 1 << 20));
    // a card that holds the dense weights and the reserve but not the window: refused with the largest that fits
    let edge = qwen4_window(0);
    let room = 300 * MIB;
    let free_mib = (edge.mandatory_bytes() + QWEN4_KV.vram_fixed_bytes + room).div_ceil(MIB);
    let tight = qwen4_window(free_mib).check_context(&QWEN4_KV, 1 << 20).unwrap_err();
    let for_kv = qwen4_window(free_mib).free_bytes - edge.mandatory_bytes();
    assert_eq!(tight.largest_tokens, QWEN4_KV.largest_context(for_kv));
    assert!(tight.largest_tokens < 1 << 20 && tight.largest_tokens > 262_144);
    assert_eq!(qwen4_window(free_mib).check_context(&QWEN4_KV, tight.largest_tokens), Ok(()));
    // nothing left once the dense weights and the reserve are counted: no context at all
    assert_eq!(qwen4_window(1_000).check_context(&QWEN4_KV, 262_144).unwrap_err().largest_tokens, 0);
}
