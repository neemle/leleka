//! Pins the stack configuration rules: chunk loans take the smallest rung that holds them, the default chunk is an
//! admitted capacity, the conversation cache is on by default, KV defaults to INT8 and plan errors keep their class.

use super::{
    ADMITTED_CAPACITIES, Error, ExpertBlobSizes, KvFormat, LoanTier, PlanError, PrefillLayoutOptions, StackConfig,
    TURN_TOKEN, parked_bytes_per_token, plan_error, prefill_bytes, prefill_layout_options, tier_for,
};
use leleka_context::geometry::QsaGeometry;

#[test]
fn a_chunk_borrows_the_smallest_rung_that_holds_it() {
    let roles = (0..48).map(|l| [700_000 + 4096 * l, 700_000, 900_000]).collect();
    let blobs = ExpertBlobSizes::from_layer_bytes(leleka_cuda_driver::FLASH_NEXT.geometry.dims(), roles).unwrap();
    let layout = prefill_layout_options(8192, 262_144, &blobs);
    let tiers: Vec<LoanTier> = [(512usize, 600usize), (2048, 900)]
        .into_iter()
        .map(|(rows, slots)| LoanTier { rows, layout: PrefillLayoutOptions { capacity: rows, ..layout }, slots })
        .collect();
    assert_eq!(tier_for(&tiers, 1).map(|t| t.rows), Some(512));
    assert_eq!(tier_for(&tiers, 512).map(|t| t.rows), Some(512));
    assert_eq!(tier_for(&tiers, 513).map(|t| t.rows), Some(2048));
    assert_eq!(tier_for(&tiers, 2048).map(|t| t.slots), Some(900));
    assert!(tier_for(&tiers, 2049).is_none(), "above the ladder the chunk borrows the full loan");
    assert!(tier_for(&[], 100).is_none());
    // the arena of a smaller rung is smaller
    assert!(prefill_bytes(tiers[0].layout).unwrap() < prefill_bytes(tiers[1].layout).unwrap());
    assert!(prefill_bytes(tiers[1].layout).unwrap() < prefill_bytes(layout).unwrap());
}

#[test]
fn the_default_chunk_is_an_admitted_capacity_and_validation_follows_the_prefill_rules() {
    let config = StackConfig::new(4096, &crate::settings::Settings::from_environment());
    assert!(ADMITTED_CAPACITIES.contains(&config.capacity));
    for capacity in [256usize, 1024, 8192] {
        assert!(StackConfig { capacity, ..config.clone() }.validate(QsaGeometry::TRAINED).is_ok(), "{capacity}");
    }
    for capacity in [0usize, 255, 300, 16384, 32768] {
        assert!(StackConfig { capacity, ..config.clone() }.validate(QsaGeometry::TRAINED).is_err(), "{capacity}");
    }
    assert!(StackConfig { max_context: 0, ..config.clone() }.validate(QsaGeometry::TRAINED).is_err());
    assert!(StackConfig { cpu_workers: 0, ..config.clone() }.validate(QsaGeometry::TRAINED).is_err());
    assert!(StackConfig { cpu_workers: 65, ..config.clone() }.validate(QsaGeometry::TRAINED).is_err());
    assert!(StackConfig { max_context: i64::MAX, ..config }.validate(QsaGeometry::TRAINED).is_err());
}

#[test]
fn the_conversation_cache_is_on_by_default_with_the_original_settings() {
    let config = StackConfig::new(4096, &crate::settings::Settings::from_environment());
    let conversation = config.conversation.as_ref().expect("--prompt-cache 6 is the default, as in the Original");
    assert_eq!(
        (conversation.prompt_cache, conversation.prompt_cache_every, conversation.prompt_cache_root),
        (6, 16_384, 2048)
    );
    assert_eq!(conversation.turn_token, Some(TURN_TOKEN));
    assert!(config.validate(QsaGeometry::TRAINED).is_ok());
    assert!(
        StackConfig { conversation: None, ..config }.validate(QsaGeometry::TRAINED).is_ok(),
        "the cache can be turned off"
    );
}

#[test]
fn kv_defaults_to_the_production_int8_window_and_refuses_unported_formats() {
    let config = StackConfig::new(4096, &crate::settings::Settings::from_environment());
    assert_eq!((config.kv_format, config.kv_resident), (KvFormat::Int8, 32_768));
    assert_eq!(config.kv_footprint(QsaGeometry::TRAINED, 12).map(|f| f.resident_pages), Some(8192));
    for kv_resident in [0usize, 1, 20_480, 40_000, 262_144] {
        assert!(StackConfig { kv_resident, ..config.clone() }.validate(QsaGeometry::TRAINED).is_ok(), "{kv_resident}");
    }
    assert!(StackConfig { kv_resident: 524_292, ..config.clone() }.validate(QsaGeometry::TRAINED).is_err());
    for kv_format in [KvFormat::Fp16, KvFormat::Q4_0, KvFormat::K8V4, KvFormat::Int8Keyless] {
        assert_eq!(
            StackConfig { kv_format, ..config.clone() }.validate(QsaGeometry::TRAINED),
            Err(Error::Unsupported(crate::qwen_forward::contract::Stage::Session))
        );
    }
}

#[test]
fn plan_errors_keep_their_class() {
    assert_eq!(plan_error(PlanError::InvalidInput), Error::InvalidDimension);
    assert_eq!(plan_error(PlanError::Overflow), Error::Overflow);
}

#[test]
fn a_parked_token_costs_the_cells_of_every_sparse_layer_of_the_model() {
    let flash = leleka_cuda_driver::FLASH_NEXT.geometry.dims().qsa_layers();
    let qwen4 = leleka_cuda_driver::QWEN4_35B.geometry.dims().qsa_layers();
    assert_eq!(parked_bytes_per_token(flash), 12 * 1184);
    assert_eq!(parked_bytes_per_token(qwen4), 10 * 1184);
}
