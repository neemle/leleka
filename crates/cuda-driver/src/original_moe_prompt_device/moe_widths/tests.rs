//! The routed-expert widths of each kernel set, and the host route plan under both expert counts.

use super::MoeWidths;
use crate::original_moe_prompt_device::route_plan::route_plan;
use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

#[test]
fn flash_next_widths_are_the_literals_they_replace() {
    let m = MoeWidths::of(FLASH_NEXT.geometry.dims());
    assert_eq!((m.n, m.experts, m.used, m.shared_ff), (2560, 512, 10, 640));
    assert_eq!(m.scratch_bytes(), 2560 * 640 * 2);
    assert_eq!(m.shared_matrices(), [(640, 2560), (640, 2560), (2560, 640)]);
    assert_eq!(m.route_bytes(7), 7 * 10 * 4);
    assert!(m.is_trackable());
}

#[test]
fn qwen4_widths_follow_its_expert_shape() {
    let m = MoeWidths::of(QWEN4_35B.geometry.dims());
    assert_eq!((m.n, m.experts, m.used, m.shared_ff), (2048, 256, 8, 512));
    assert_eq!(m.scratch_bytes(), 2048 * 512 * 2);
    assert_eq!(m.shared_matrices(), [(512, 2048), (512, 2048), (2048, 512)]);
    assert_eq!(m.route_bytes(513), 513 * 8 * 4);
    assert!(m.is_trackable());
}

fn ids(rows: &[&[i32]]) -> Vec<u8> {
    rows.iter().flat_map(|row| row.iter().flat_map(|id| id.to_le_bytes())).collect()
}

#[test]
fn a_flash_route_plan_groups_rows_by_ascending_expert() {
    let m = MoeWidths::of(FLASH_NEXT.geometry.dims());
    let first: Vec<i32> = (0..10).collect();
    let second: Vec<i32> = (5..15).collect();
    let plan = route_plan(&ids(&[&first, &second]), 2, m).unwrap();
    assert_eq!(plan.order, (0..15).collect::<Vec<u32>>());
    assert_eq!(plan.counts[..5], [1; 5]);
    assert_eq!(plan.counts[5..10], [2; 5]);
    assert_eq!(plan.slot_map.len(), 20);
}

#[test]
fn a_qwen4_route_plan_takes_eight_ids_per_row_and_refuses_an_id_past_its_256_experts() {
    let m = MoeWidths::of(QWEN4_35B.geometry.dims());
    let row: Vec<i32> = (248..256).collect();
    let plan = route_plan(&ids(&[&row, &row, &row]), 3, m).unwrap();
    assert_eq!(plan.order, (248..256).collect::<Vec<u32>>());
    assert_eq!(plan.counts, [3; 8]);
    assert_eq!(plan.source_rows.len(), 24);
    let bad: Vec<i32> = (249..257).collect();
    assert!(route_plan(&ids(&[&bad]), 1, m).is_err());
}

#[test]
fn a_repeated_id_in_one_row_is_refused_under_both_models() {
    for dims in [FLASH_NEXT.geometry.dims(), QWEN4_35B.geometry.dims()] {
        let m = MoeWidths::of(dims);
        let mut row: Vec<i32> = (0..m.used as i32).collect();
        row[m.used - 1] = 0;
        assert!(route_plan(&ids(&[&row]), 1, m).is_err());
    }
}
