//! Pins the staging capacity of a window (STRA-409): Flash-Next keeps its 16 staged experts whatever the window
//! width, and a set without a CPU expert tier stages every expert the rows can route, up to the PCIe fetch bound.

use super::*;
use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

fn geometry(set: &KernelSet, max_t: usize) -> OriginalVerifyGeometry {
    let staging_blobs = OriginalVerifyExtent::staging_blobs_of(set, max_t);
    let extent = OriginalVerifyExtent { max_t, max_cells: 4096, max_expert_blob: 1 << 21, staging_blobs };
    OriginalVerifyGeometry::of_model(set.geometry.dims(), extent)
}

#[test]
fn flash_next_stages_sixteen_experts_at_every_window_width() {
    for max_t in 2..=8 {
        assert_eq!(OriginalVerifyExtent::staging_blobs_of(&FLASH_NEXT, max_t), 16, "window {max_t}");
        let layout = OriginalVerifyLayout::new(geometry(&FLASH_NEXT, max_t)).unwrap();
        assert_eq!(layout.span("staging").unwrap().bytes, 16 << 21, "window {max_t}");
    }
}

#[test]
fn a_set_without_a_cpu_tier_stages_every_expert_the_rows_can_route() {
    const { assert!(!QWEN4_35B.cpu_expert_tier && FLASH_NEXT.cpu_expert_tier) };
    let wanted = [(2, 16), (3, 24), (4, 32), (6, 48), (8, 64)];
    for (max_t, blobs) in wanted {
        assert_eq!(OriginalVerifyExtent::staging_blobs_of(&QWEN4_35B, max_t), blobs, "window {max_t}");
        let g = geometry(&QWEN4_35B, max_t);
        assert!(g.validate().is_ok(), "window {max_t}");
        assert_eq!(OriginalVerifyLayout::new(g).unwrap().span("staging").unwrap().bytes, blobs << 21);
    }
}

#[test]
fn the_staging_never_exceeds_the_pcie_fetch_bound_nor_vanishes() {
    let mut g = geometry(&QWEN4_35B, 8);
    for refused in [0, MAX_PCIE_FETCHES + 1] {
        g.staging_blobs = refused;
        assert!(g.validate().is_err(), "{refused} staged experts");
    }
    g.staging_blobs = MAX_PCIE_FETCHES;
    assert!(g.validate().is_ok());
}
