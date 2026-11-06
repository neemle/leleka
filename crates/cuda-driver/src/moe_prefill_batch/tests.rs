//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn stage_slots_follow_program_order_and_sizes_match_roles() {
    for (index, stage) in STAGES.into_iter().enumerate() {
        assert_eq!(stage.slot(), index);
    }
    assert_eq!(MoeBatchStage::Logits.bytes(64), 64 * 512 * 4);
    assert_eq!(MoeBatchStage::RouteWeights.bytes(3), 3 * 10 * 4);
    assert_eq!(MoeBatchStage::ShH.bytes(2), 2 * 640 * 2);
    assert_eq!(MoeBatchStage::MixedH.bytes(2), 2 * 2560 * 2);
    assert_eq!(MoeBatchStage::Sg.bytes(5), 5 * 4);
    assert_eq!(MoeBatchStage::Bo.bytes(2), 2 * 2560 * 4);
    assert!(MoeBatchStage::MixedH.is_half() && MoeBatchStage::ShH.is_half());
    assert!(!MoeBatchStage::Shared.is_half());
    assert_eq!(MOE_BATCH_SCRATCH_BYTES, 3_276_800);
}

#[test]
fn the_combine_only_program_starts_at_the_last_status_slot() {
    // `begin_combine` starts with `checks == Bo.slot()`: the single scanned slot is the last one, every earlier
    // slot stays zero, and a refusal there is attributed to `Bo`.
    assert_eq!(MoeBatchStage::Bo.slot(), SLOTS - 1);
    let mut statuses = [0u32; SLOTS];
    assert_eq!(decode_statuses(&bytes(&statuses), SLOTS).unwrap(), None);
    statuses[MoeBatchStage::Bo.slot()] = 1;
    assert_eq!(
        decode_statuses(&bytes(&statuses), SLOTS).unwrap(),
        Some(MoeBatchStage::Bo)
    );
    // A stray bit in a slot the combine-only program never scans would also be 1 and so reported as that
    // stage; the zero kernel clears every slot first, so this cannot happen without a driver fault.
    statuses[MoeBatchStage::Bo.slot()] = 0;
    statuses[MoeBatchStage::Sg.slot()] = 2;
    assert!(decode_statuses(&bytes(&statuses), SLOTS).is_err());
}

#[test]
fn program_has_one_fixed_order_and_combine_is_the_only_tail() {
    let mut step = Step::Images;
    let mut seen = Vec::new();
    while step != Step::Done {
        seen.push(step);
        step = step.next();
    }
    assert_eq!(
        seen,
        [
            Step::Images,
            Step::Router,
            Step::Gate,
            Step::Up,
            Step::Swiglu,
            Step::Down,
            Step::Scalar,
            Step::Combine
        ]
    );
    assert_eq!(Step::Done.next(), Step::Done);
}

#[test]
fn earliest_status_in_program_order_is_the_refusal() {
    let mut words = [0u32; SLOTS];
    assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap(), None);
    words[MoeBatchStage::Shared.slot()] = 1;
    words[MoeBatchStage::Bo.slot()] = 1;
    assert_eq!(
        decode_statuses(&bytes(&words), SLOTS).unwrap(),
        Some(MoeBatchStage::Shared)
    );
    words[MoeBatchStage::Logits.slot()] = 1;
    assert_eq!(
        decode_statuses(&bytes(&words), SLOTS).unwrap(),
        Some(MoeBatchStage::Logits)
    );
}

#[test]
fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
    let mut words = [0u32; SLOTS];
    words[MoeBatchStage::Sg.slot()] = 1;
    assert!(matches!(
        decode_statuses(&bytes(&words), MoeBatchStage::Sg.slot()),
        Err(Error::InvalidDriverValue(_))
    ));
    words[MoeBatchStage::Sg.slot()] = 2;
    assert!(matches!(
        decode_statuses(&bytes(&words), SLOTS),
        Err(Error::InvalidDriverValue(_))
    ));
    assert!(matches!(
        decode_statuses(&bytes(&words)[..STATUS_BYTES - 4], SLOTS),
        Err(Error::InvalidQwenShape)
    ));
    assert!(matches!(
        decode_statuses(&bytes(&[0; SLOTS]), SLOTS + 1),
        Err(Error::InvalidQwenShape)
    ));
}

#[test]
fn kernel_table_is_closed_and_dequantizers_are_indexed_by_format() {
    for (index, kernel) in MOE_KERNELS.into_iter().enumerate() {
        assert_eq!(kernel.index(), index);
    }
    let mut entries: Vec<_> = MOE_KERNELS
        .into_iter()
        .map(|k| k.entry().to_owned())
        .collect();
    entries.sort();
    entries.dedup();
    assert_eq!(entries.len(), MOE_KERNELS.len());
    let formats = [
        GdnNativeFormat::Q8_0,
        GdnNativeFormat::Q4K,
        GdnNativeFormat::Q5K,
        GdnNativeFormat::Q6K,
        GdnNativeFormat::Iq4Nl,
        GdnNativeFormat::Iq4Xs,
    ];
    for (index, format) in formats.into_iter().enumerate() {
        assert_eq!(format_index(format), index);
    }
    // The shared expert's real matrices: gate / up 640 x 2560, down 2560 x 640.
    assert_eq!(GdnNativeFormat::Q4K.matrix_bytes(FF, N).unwrap(), 921_600);
    assert_eq!(GdnNativeFormat::Q5K.matrix_bytes(FF, N).unwrap(), 1_126_400);
    assert_eq!(GdnNativeFormat::Q6K.matrix_bytes(FF, N).unwrap(), 1_344_000);
    assert_eq!(GdnNativeFormat::Iq4Xs.matrix_bytes(FF, N).unwrap(), 870_400);
    assert_eq!(
        GdnNativeFormat::Q8_0.matrix_bytes(N, FF).unwrap(),
        1_740_800
    );
    assert_eq!(GdnNativeFormat::Iq4Nl.matrix_bytes(N, FF).unwrap(), 921_600);
}

#[test]
fn combine_row_map_must_be_a_permutation_of_the_routed_rows() {
    let identity: Vec<i32> = (0..30).collect();
    assert!(check_slot_map(&identity, 3).is_ok());
    let mut reversed = identity.clone();
    reversed.reverse();
    assert!(check_slot_map(&reversed, 3).is_ok());
    let mut duplicate = identity.clone();
    duplicate[5] = 4;
    let mut high = identity.clone();
    high[0] = 30;
    let mut negative = identity.clone();
    negative[0] = -1;
    for bad in [duplicate, high, negative, identity[..29].to_vec()] {
        assert!(matches!(
            check_slot_map(&bad, 3),
            Err(Error::InvalidQwenShape)
        ));
    }
    assert_eq!(SLOT_BYTES, 2560);
}

#[test]
fn route_launch_covers_eight_tokens_per_block() {
    for (tokens, blocks) in [(1usize, 1u32), (8, 1), (9, 2), (64, 8)] {
        assert_eq!(tokens.div_ceil(8) as u32, blocks);
    }
    assert_eq!(linear(1).unwrap(), ([1, 1, 1], [256, 1, 1]));
    assert_eq!(linear(257).unwrap().0, [2, 1, 1]);
}

#[test]
fn bindings_refuse_overlap_and_rebinding_to_a_different_range() {
    let a = ffi::BufferHandle::synthetic(0x1000);
    let b = ffi::BufferHandle::synthetic(0x2000);
    let overlapping = ffi::BufferHandle::synthetic(0x1800);
    let mut bindings = Bindings::new();
    bindings.bind(Role::Logits, a, 0x1000).unwrap();
    bindings.bind(Role::Ids, b, 0x1000).unwrap();
    bindings.bind(Role::Logits, a, 0x1000).unwrap();
    assert!(matches!(
        bindings.bind(Role::Logits, b, 0x1000),
        Err(Error::InvalidQwenShape)
    ));
    assert!(matches!(
        bindings.bind(Role::Weights, overlapping, 0x100),
        Err(Error::OutputAliasesInput)
    ));
    assert!(bindings.get(Role::Weights).is_err());
    assert!(bindings.get(Role::Ids).unwrap() == (b, 0x1000));
}

#[test]
fn unpinned_artifact_fails_closed_and_pins_check_length_and_digest() {
    static GOOD: &[u8] = b".version 8.0\n\0";
    assert!(matches!(
        pinned(GOOD, 0, [0; 32]),
        Err(Error::InvalidDriverValue(_))
    ));
    let digest = crate::qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]);
    assert!(pinned(GOOD, GOOD.len() - 1, digest).is_ok());
    assert!(pinned(GOOD, GOOD.len() - 2, digest).is_err());
    let mut wrong = digest;
    wrong[0] ^= 1;
    assert!(pinned(GOOD, GOOD.len() - 1, wrong).is_err());
}
