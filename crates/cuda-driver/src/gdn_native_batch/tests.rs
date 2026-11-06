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
    assert_eq!(GdnBatchStage::NextState.bytes(7), 3_145_728);
    assert_eq!(GdnBatchStage::NextHistory.bytes(7), 122_880);
    assert_eq!(GdnBatchStage::Qkv.bytes(3), 3 * 40_960);
    assert_eq!(GdnBatchStage::Ab.elements(5), 5 * 96);
    assert_eq!(GdnBatchStage::Y16.bytes(2), 2 * 6144 * 2);
    assert_eq!(GdnBatchStage::MixedH.bytes(2), 2 * 2560 * 2);
    assert_eq!(GdnBatchStage::Bo.bytes(2), 2 * 2560 * 4);
    assert!(GdnBatchStage::MixedH.is_half() && GdnBatchStage::Y16.is_half());
    assert!(!GdnBatchStage::Y.is_half());
}

#[test]
fn program_has_one_fixed_order_and_ends() {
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
            Step::Qkv,
            Step::Z,
            Step::Ab,
            Step::Gates,
            Step::Conv,
            Step::L2,
            Step::Recurrence,
            Step::OutNorm,
            Step::Out
        ]
    );
    assert_eq!(Step::Done.next(), Step::Done);
}

#[test]
fn earliest_status_in_program_order_is_the_refusal() {
    let mut words = [0u32; SLOTS];
    assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap(), None);
    words[GdnBatchStage::Beta.slot()] = 1;
    words[GdnBatchStage::NextState.slot()] = 1;
    assert_eq!(
        decode_statuses(&bytes(&words), SLOTS).unwrap(),
        Some(GdnBatchStage::Beta)
    );
    words[GdnBatchStage::Qkv.slot()] = 1;
    assert_eq!(
        decode_statuses(&bytes(&words), SLOTS).unwrap(),
        Some(GdnBatchStage::Qkv)
    );
}

#[test]
fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
    let mut words = [0u32; SLOTS];
    words[GdnBatchStage::Y.slot()] = 1;
    assert!(matches!(
        decode_statuses(&bytes(&words), GdnBatchStage::Y.slot()),
        Err(Error::InvalidDriverValue(_))
    ));
    words[GdnBatchStage::Y.slot()] = 2;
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
fn native_formats_have_the_original_block_geometry() {
    assert_eq!(
        GdnNativeFormat::Q6K.matrix_bytes(10_240, 2_560).unwrap(),
        21_504_000
    );
    assert_eq!(
        GdnNativeFormat::Q8_0.matrix_bytes(2, 64).unwrap(),
        2 * 2 * 34
    );
    assert_eq!(GdnNativeFormat::Iq4Nl.matrix_bytes(1, 32).unwrap(), 18);
    assert_eq!(GdnNativeFormat::Iq4Xs.matrix_bytes(1, 256).unwrap(), 136);
    assert_eq!(GdnNativeFormat::Q4K.matrix_bytes(1, 256).unwrap(), 144);
    assert_eq!(GdnNativeFormat::Q5K.matrix_bytes(1, 256).unwrap(), 176);
    for (rows, cols) in [(0, 256), (1, 0), (1, 255)] {
        assert!(GdnNativeFormat::Q6K.matrix_bytes(rows, cols).is_err());
    }
    let types: Vec<u32> = [
        GdnNativeFormat::Q8_0,
        GdnNativeFormat::Q4K,
        GdnNativeFormat::Q5K,
        GdnNativeFormat::Q6K,
        GdnNativeFormat::Iq4Nl,
        GdnNativeFormat::Iq4Xs,
    ]
    .into_iter()
    .map(GdnNativeFormat::ggml_type)
    .collect();
    assert_eq!(types, [8, 12, 13, 14, 20, 23]);
}

#[test]
fn kernel_table_is_closed_and_indexed_by_position() {
    for (index, kernel) in KERNELS.into_iter().enumerate() {
        assert_eq!(kernel.index(), index);
        assert!(!kernel.entry().to_bytes().is_empty());
    }
    let mut entries: Vec<_> = KERNELS.into_iter().map(|k| k.entry().to_owned()).collect();
    entries.sort();
    entries.dedup();
    assert_eq!(entries.len(), KERNELS.len());
    assert_eq!(KERNELS.into_iter().filter(|k| k.is_dequant()).count(), 6);
}

#[test]
fn linear_launches_cover_every_item_in_256_blocks() {
    assert_eq!(linear(1).unwrap(), ([1, 1, 1], [256, 1, 1]));
    assert_eq!(linear(256).unwrap().0, [1, 1, 1]);
    assert_eq!(linear(257).unwrap().0, [2, 1, 1]);
    assert_eq!(linear(GDN_BATCH_MAX_TOKENS * C).unwrap().0[0], 81_920);
}

#[test]
fn bindings_refuse_overlap_and_rebinding_to_a_different_range() {
    let a = ffi::BufferHandle::synthetic(0x1000);
    let b = ffi::BufferHandle::synthetic(0x2000);
    let overlapping = ffi::BufferHandle::synthetic(0x1800);
    let mut bindings = Bindings::new();
    bindings.bind(Role::Qkv, a, 0x1000).unwrap();
    bindings.bind(Role::Z, b, 0x1000).unwrap();
    bindings.bind(Role::Qkv, a, 0x1000).unwrap();
    assert!(matches!(
        bindings.bind(Role::Qkv, b, 0x1000),
        Err(Error::InvalidQwenShape)
    ));
    assert!(matches!(
        bindings.bind(Role::Qkv, a, 0x800),
        Err(Error::InvalidQwenShape)
    ));
    assert!(matches!(
        bindings.bind(Role::Gate, overlapping, 0x100),
        Err(Error::OutputAliasesInput)
    ));
    assert!(bindings.get(Role::Gate).is_err());
    assert!(bindings.get(Role::Z).unwrap() == (b, 0x1000));
}

#[test]
fn unpinned_artifacts_fail_closed_and_pins_check_length_and_digest() {
    static GOOD: &[u8] = b".version 8.0\n\0";
    assert!(matches!(
        pinned(GOOD, 0, [0; 32], "x"),
        Err(Error::InvalidDriverValue(_))
    ));
    let digest = crate::qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]);
    assert!(pinned(GOOD, GOOD.len() - 1, digest, "x").is_ok());
    assert!(pinned(GOOD, GOOD.len() - 2, digest, "x").is_err());
    let mut wrong = digest;
    wrong[0] ^= 1;
    assert!(pinned(GOOD, GOOD.len() - 1, wrong, "x").is_err());
    static NO_NUL: &[u8] = b".version 8.0\n";
    assert!(pinned(NO_NUL, NO_NUL.len(), digest, "x").is_err());
}
