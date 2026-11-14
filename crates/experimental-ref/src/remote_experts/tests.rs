//! Tests of the second-GPU expert tier: device meta layout, expert selection and open failures, slot rounding,
//! dispatch grouping and validation, the meta image with scatter, and the device buffer budget.

use super::*;

/// The remote device of a test: its index, the visible device count and its free memory.
fn remote_device(device: i32, device_count: i32, free_bytes: u64) -> RemoteDevice {
    RemoteDevice { device, device_count, free_bytes }
}

/// The slot count and table size of a test tier.
fn open_shape(slots: i32, layers: i64, experts: i64) -> OpenShape {
    OpenShape { slots, layers, experts }
}

/// The ranked experts, the primary's residency test and the claim table of a test tier.
fn candidates<'a>(
    ranked: &'a [(i32, i32)],
    primary_has: &'a dyn Fn(i32, i32) -> bool,
    claimed: &'a mut [u8],
) -> Candidates<'a> {
    Candidates { ranked, primary_has, claimed }
}

/// The routing width of a test dispatch.
fn route_shape(token_count: i64, experts_per_token: i64) -> RouteShape {
    RouteShape { token_count, experts_per_token }
}

/// A primary verifier that knows nothing: every routed expert is a candidate for the helper.
const NO_PRIMARY: PrimaryView<'static> = PrimaryView { kind: None, res: None };

fn canonical() -> ExpertSizes {
    ExpertSizes { native: false, max_blob: 1_382_400, blob_bytes: Vec::new() }
}

#[test]
fn meta_layout_is_the_c_struct() {
    assert_eq!(META_START_OFFSET, 640);
    assert_eq!(META_DST_OFFSET, 964);
    assert_eq!(META_TOK_OFFSET, 1284);
    assert_eq!(META_COUNT_OFFSET, 1604);
    assert_eq!(META_BYTES, 1608);
    assert_eq!(CAP, 80);
}

#[test]
fn selection_skips_primary_claimed_duplicates_and_out_of_range() {
    let ranked = [(0, 1), (0, 1), (9, 0), (0, 99), (-1, 0), (1, 2), (2, 3), (1, 5), (3, 3)];
    let mut claimed = vec![0u8; 4 * 8];
    claimed[2 * 8 + 3] = 1; // (2,3) taken by another tier
    let primary = |l: i32, e: i32| (l, e) == (1, 2);
    let sizes = canonical();
    let plan = plan_open(
        remote_device(1, 2, 24 << 30),
        open_shape(3, 4, 8),
        candidates(&ranked, &primary, &mut claimed),
        &sizes,
    ).unwrap();
    assert_eq!(plan.selected, [(0, 1), (1, 5), (3, 3)]);
    assert_eq!(plan.slot_of(1, 5), 1);
    assert_eq!(plan.slot_of(1, 2), -1);
    assert_eq!(plan.layers_present, [1, 1, 0, 1]);
    // claimed now marks the helper's experts, and nothing else new
    let marked: Vec<usize> = claimed
        .iter()
        .enumerate()
        .filter(|(_, v)| **v == 1)
        .map(|(i, _)| i)
        .collect();
    let want: std::collections::BTreeSet<usize> = [1, 2 * 8 + 3, 8 + 5, 3 * 8 + 3].into_iter().collect();
    assert_eq!(marked, want.into_iter().collect::<Vec<_>>());
    assert_eq!(plan.needed_bytes, 3 * 1_382_400);
}

#[test]
fn open_failures_leave_claimed_untouched() {
    let mut claimed = vec![0u8; 32];
    let before = claimed.clone();
    let sizes = canonical();
    assert_bad_arguments_refused(&mut claimed, &sizes);
    assert_resource_failures(&mut claimed, &sizes);
    assert_eq!(claimed, before);
    // the boundary is inclusive
    let none = |_: i32, _: i32| false;
    let need = 2 * 1_382_400 + RESERVE_BYTES;
    let ranked = [(0, 0), (0, 1)];
    let candidates = candidates(&ranked, &none, &mut claimed);
    assert!(plan_open(remote_device(1, 2, need), open_shape(2, 4, 8), candidates, &sizes).is_ok());
}

fn assert_bad_arguments_refused(claimed: &mut [u8], sizes: &ExpertSizes) {
    let none = |_: i32, _: i32| false;
    let bad = Err(RemoteError::BadArguments);
    let mut open = |device: RemoteDevice, size: OpenShape, ranked: &[(i32, i32)]| {
        plan_open(device, size, candidates(ranked, &none, claimed), sizes)
    };
    assert_eq!(open(remote_device(0, 2, 1 << 40), open_shape(2, 4, 8), &[(0, 0)]), bad);
    assert_eq!(open(remote_device(2, 2, 1 << 40), open_shape(2, 4, 8), &[(0, 0)]), bad);
    assert_eq!(open(remote_device(1, 2, 1 << 40), open_shape(0, 4, 8), &[(0, 0)]), bad);
    assert_eq!(open(remote_device(1, 2, 1 << 40), open_shape(2, 4, 8), &[]), bad);
    assert_eq!(open(remote_device(1, 2, 1 << 40), open_shape(2, 4, 7), &[(0, 0)]), bad);
}

fn assert_resource_failures(claimed: &mut [u8], sizes: &ExpertSizes) {
    let none = |_: i32, _: i32| false;
    let all = |_: i32, _: i32| true;
    let plan = candidates(&[(0, 0)], &all, claimed);
    assert_eq!(
        plan_open(remote_device(1, 2, 1 << 40), open_shape(2, 4, 8), plan, sizes),
        Err(RemoteError::NoUnclaimedExperts)
    );
    // 2 slots of 1.38 MB plus 512 MiB do not fit in 512 MiB
    let two = candidates(&[(0, 0), (0, 1)], &none, claimed);
    let e = plan_open(remote_device(1, 2, 512 << 20), open_shape(2, 4, 8), two, sizes).unwrap_err();
    assert!(matches!(e, RemoteError::SlotsLeaveLessThanReserve { .. }));
    assert_eq!(
        e.message(1),
        "CUDA1 experts: slots leave less than 512 MiB free; reduce --expert-cache-device1"
    );
}

#[test]
fn native_packs_round_slots_up_to_256_and_keep_each_layers_size() {
    let sizes = ExpertSizes { native: true, max_blob: 2000, blob_bytes: vec![1000, 1025, 2000, 513] };
    assert_eq!(sizes.slot_cost(0), 1024);
    assert_eq!(sizes.slot_cost(1), 1280);
    let mut claimed = vec![0u8; 4 * 2];
    let none = |_: i32, _: i32| false;
    let ranked = [(1, 0), (3, 1), (0, 0)];
    let candidates = candidates(&ranked, &none, &mut claimed);
    let plan = plan_open(remote_device(1, 2, 1 << 30), open_shape(3, 4, 2), candidates, &sizes).unwrap();
    assert_eq!(plan.slot_sizes, [1025, 513, 1000]);
    assert_eq!(plan.needed_bytes, 1280 + 768 + 1024);
}

fn plan_for_dispatch() -> RemotePlan {
    let mut claimed = vec![0u8; 3 * 16];
    let none = |_: i32, _: i32| false;
    // layer 1 holds experts 4, 9, 2 (slots 0, 1, 2); layer 0 holds expert 7 (slot 3)
    plan_open(
        remote_device(1, 2, 1 << 40),
        open_shape(4, 3, 16),
        candidates(&[(1, 4), (1, 9), (1, 2), (0, 7)], &none, &mut claimed),
        &canonical(),
    )
    .unwrap()
}

#[test]
fn dispatch_groups_by_expert_in_first_appearance_order() {
    let plan = plan_for_dispatch();
    // 2 tokens x 10 routes; layer 1
    let mut ids = vec![0i32; 20];
    ids[..10].copy_from_slice(&[4, 3, 9, 5, 6, 8, 10, 11, 12, 13]);
    ids[10..].copy_from_slice(&[9, 4, 1, 2, 0, 3, 5, 6, 7, 8]);
    let d = dispatch(&plan, 1, &ids, route_shape(2, 10), NO_PRIMARY).unwrap();
    assert_eq!(d.groups, [Group { expert: 4, slot: 0 }, Group { expert: 9, slot: 1 }, Group { expert: 2, slot: 2 }]);
    assert_eq!(d.start, [0, 2, 4, 5]);
    assert_eq!(d.original_row, [0, 11, 2, 10, 13]);
    assert_eq!(d.tok, [0, 1, 0, 1, 1]);
    assert_eq!(d.dst, [0, 1, 2, 3, 4]);
    assert_eq!(d.computed, 5);
    assert_eq!(d.owned.iter().filter(|o| **o == 1).count(), 5);
    assert_eq!(d.returned_bytes(), 5 * 2560 * 4);
    assert_eq!(d.full_row_bytes(), 20 * 2560 * 4);
}

#[test]
fn dispatch_respects_kind_primary_residency_and_missing_layers() {
    let plan = plan_for_dispatch();
    let ids: Vec<i32> = vec![4, 9, 2, 0, 1, 3, 5, 6, 8, 10];
    let mut kind = vec![-1i32; 10];
    kind[1] = 2; // expert 9 was already served on the primary
    let d = dispatch(&plan, 1, &ids, route_shape(1, 10), PrimaryView { kind: Some(&kind), res: None }).unwrap();
    assert_eq!(d.original_row, [0, 2]);
    // the primary holds expert 4 of layer 1
    let mut res = vec![-1i32; 3 * 16];
    res[16 + 4] = 5;
    let d = dispatch(&plan, 1, &ids, route_shape(1, 10), PrimaryView { kind: None, res: Some(&res) }).unwrap();
    assert_eq!(d.original_row, [1, 2]);
    // a layer the helper holds nothing of
    let d = dispatch(&plan, 2, &ids, route_shape(1, 10), NO_PRIMARY).unwrap();
    assert!(d.is_empty() && d.owned.iter().all(|o| *o == 0));
    assert!(d.start.is_empty());
    // out-of-range experts are ignored
    let d = dispatch(&plan, 1, &[-3, 99, 4, 4, 4, 4, 4, 4, 4, 4], route_shape(1, 10), NO_PRIMARY).unwrap();
    assert_eq!(d.groups.len(), 1);
    assert_eq!(d.original_row.len(), 8);
}

#[test]
fn dispatch_validation() {
    let plan = plan_for_dispatch();
    let ids = vec![0i32; 100];
    for (layer, n_tok, k) in [(1, 0, 10), (1, 9, 10), (1, 1, 9), (-1, 1, 10), (3, 1, 10)] {
        assert_eq!(
            dispatch(&plan, layer, &ids, route_shape(n_tok, k), NO_PRIMARY),
            Err(RemoteError::InvalidDispatch),
            "{layer} {n_tok} {k}"
        );
    }
    assert!(dispatch(&plan, 1, &ids, route_shape(8, 10), NO_PRIMARY).is_ok());
}

#[test]
fn meta_image_and_scatter() {
    let plan = plan_for_dispatch();
    let ids: Vec<i32> = vec![4, 9, 4, 0, 1, 3, 5, 6, 8, 10];
    let d = dispatch(&plan, 1, &ids, route_shape(1, 10), NO_PRIMARY).unwrap();
    let img = RemoteMeta::to_bytes(&d, &|slot| 0x1000_0000 + slot as u64 * 0x10_0000);
    assert_eq!(u64::from_le_bytes(img[0..8].try_into().unwrap()), 0x1000_0000);
    assert_eq!(u64::from_le_bytes(img[8..16].try_into().unwrap()), 0x1010_0000);
    assert_eq!(i32::from_le_bytes(img[META_START_OFFSET + 4..][..4].try_into().unwrap()), 2);
    assert_eq!(i32::from_le_bytes(img[META_START_OFFSET + 8..][..4].try_into().unwrap()), 3);
    assert_eq!(i32::from_le_bytes(img[META_COUNT_OFFSET..][..4].try_into().unwrap()), 2);
    // scatter: compact rows of width 3 return to their routed rows
    let h_out = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0];
    let mut out = vec![0.0f32; 10 * 3];
    scatter(&mut out, &h_out, &d.original_row, 3);
    assert_eq!(&out[0..3], [1.0; 3]);
    assert_eq!(&out[2 * 3..2 * 3 + 3], [2.0; 3]);
    assert_eq!(&out[3..6], [3.0; 3]); // routed row 1 (expert 9) is the group after expert 4's
    assert_eq!(out.iter().filter(|v| **v != 0.0).count(), 9);
}

#[test]
fn device_buffers_fit_a_small_budget() {
    // 80 entries x 2560 floats x 2, activation, scales, scratch, meta
    let b = device_buffer_bytes();
    assert!(b > 2_000_000 && b < 8_000_000, "{b}");
    assert_eq!(moe_hit_grouped_scratch_bytes(0, 2560, 640), 0);
    assert_eq!(native_expert_scratch_bytes(80, 640), 3 * 204_800 + ((80 * 20 * 36 + 255) & !255));
    let mut t = Totals::default();
    let d = dispatch(&plan_for_dispatch(), 1, &[4; 10], route_shape(1, 10), NO_PRIMARY).unwrap();
    t.record(&d);
    assert_eq!((t.computed, t.launched_layers), (10, 1));
}
