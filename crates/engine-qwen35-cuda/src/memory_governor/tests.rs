//! The expert bank's share of the fixed footprint, pinned for the two served models with the bank sizes their shard 0
//! headers declare.

use super::fixed_items::bank_item;
use super::{StartArgs, mapped_working_set};

const GIB: u64 = 1 << 30;
const FLASH_NEXT_BANK: u64 = 50_292_326_400;
const QWEN4_BANK: u64 = 13_119_782_912;
/// Host RAM of the two machines the profiles were measured on.
const LAPTOP: u64 = 47 * GIB;
const SERVER: u64 = 121 * GIB;

fn args(expert_source_mapped: bool, expert_bank_bytes: u64) -> StartArgs {
    StartArgs {
        geometry: leleka_context::geometry::QsaGeometry::TRAINED,
        kv_resident: leleka_cuda_driver::KV_RESIDENT_DEFAULT_CELLS,
        qsa_layers: 12,
        gpu_budget_bytes: 16 * GIB,
        kar_file_backed: None,
        kar_sparse_bytes: None,
        expert_source_mapped,
        expert_bank_bytes,
        prefix: None,
        prompt_cache: 0,
    }
}

#[test]
fn the_flash_next_working_set_is_half_of_the_ram_up_to_its_bank() {
    assert_eq!(mapped_working_set(LAPTOP, FLASH_NEXT_BANK, None), LAPTOP / 2);
    assert_eq!(mapped_working_set(SERVER, FLASH_NEXT_BANK, None), FLASH_NEXT_BANK);
}

#[test]
fn a_bank_smaller_than_half_of_the_ram_is_reserved_whole_and_no_more() {
    assert_eq!(mapped_working_set(LAPTOP, QWEN4_BANK, None), QWEN4_BANK);
    assert_eq!(mapped_working_set(SERVER, QWEN4_BANK, None), QWEN4_BANK);
}

#[test]
fn the_operator_working_set_wins_and_is_capped_by_the_served_bank() {
    assert_eq!(mapped_working_set(LAPTOP, FLASH_NEXT_BANK, Some(8.0)), 8 * GIB);
    assert_eq!(mapped_working_set(LAPTOP, QWEN4_BANK, Some(8.0)), 8 * GIB);
    assert_eq!(mapped_working_set(LAPTOP, QWEN4_BANK, Some(40.0)), QWEN4_BANK);
}

#[test]
fn a_ram_copy_of_the_bank_costs_the_served_bank() {
    for bank in [FLASH_NEXT_BANK, QWEN4_BANK] {
        assert_eq!(bank_item(&args(false, bank), 0).bytes, bank);
    }
}

#[test]
fn a_mapped_bank_costs_its_working_set() {
    assert_eq!(bank_item(&args(true, QWEN4_BANK), 7 * GIB).bytes, 7 * GIB);
}
