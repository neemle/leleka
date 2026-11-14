//! D1 `DOWN_SUB16` in the expert-group planner: the switch off is the literal plan, launch for launch; on, the down
//! projection of IQ4_NL / Q2_0 layers is `sm120_moe_down_<T>` (group-strided rows) and the PCIe pass launches
//! `PCIE_GROUP_ROWS` block rows of the kernels that stride.

use super::{
    A, EXPERTS, ExpertGroupSite, ExpertTier, Launch, MoeKnobs, OriginalVerifyExpertFormats, Rows, WINDOW_LAYERS,
    assert_abi, entries, map, plan_expert_groups, rows, test_geometry,
};
use crate::original_verify::down;

fn site(layer: usize, rows: Rows, tier: ExpertTier, down_sub16: bool) -> ExpertGroupSite {
    ExpertGroupSite { layer, rows, tier, down_sub16 }
}

/// Layer 0: IQ2_XXS gate/up with an IQ4_NL down, layer 1: IQ2_S with Q2_0, layer 2: Q4_K with Q8_0, layer 3: Q5_K with
/// Q5_1 (the two down formats that have no sub-warp kernel).
fn mixed_formats() -> OriginalVerifyExpertFormats {
    let mut fmts = [(16, 20); WINDOW_LAYERS];
    fmts[1] = (22, 42);
    fmts[2] = (12, 8);
    fmts[3] = (13, 7);
    OriginalVerifyExpertFormats::new(fmts, 2560, 640).unwrap()
}

fn plan(layer: usize, tier: ExpertTier, down_sub16: bool, knobs: &MoeKnobs) -> Vec<Launch> {
    let (m, g) = (map(), test_geometry());
    plan_expert_groups(&m, &g, knobs, &mixed_formats(), site(layer, rows(0, 3, 0), tier, down_sub16)).unwrap()
}

#[test]
fn the_switch_off_plans_the_literal_down_kernel_in_both_tiers() {
    for tier in [ExpertTier::Vram, ExpertTier::Pcie] {
        let off = plan(0, tier, false, &MoeKnobs::mode17());
        let down = off.last().unwrap();
        assert_eq!((down.entry, down.grid, down.block), ("window_moe_down_20", [320, 30, 1], [256, 1, 1]));
        assert!(std::ptr::eq(down.asset, &EXPERTS));
        assert_eq!(off.len(), 4);
    }
}

#[test]
fn layers_without_a_sub_warp_down_kernel_plan_the_same_launches_with_the_switch_on() {
    let knobs = MoeKnobs::mode17();
    for layer in [2, 3] {
        // Q8_0 and Q5_1 downs: the down kernel stays, and (no fused gate/up) so does every other launch
        assert_eq!(plan(layer, ExpertTier::Vram, true, &knobs), plan(layer, ExpertTier::Vram, false, &knobs));
        assert_eq!(
            entries(&plan(layer, ExpertTier::Pcie, true, &knobs)).last(),
            Some(&if layer == 2 { "window_moe_down_8" } else { "window_moe_down_7" })
        );
    }
}

#[test]
fn the_switch_on_replaces_only_the_down_launch_of_the_vram_tier() {
    let knobs = MoeKnobs::mode17();
    for (layer, entry, grid_x) in [(0, "sm120_moe_down_20", 80), (1, "sm120_moe_down_42", 160)] {
        let (off, on) = (plan(layer, ExpertTier::Vram, false, &knobs), plan(layer, ExpertTier::Vram, true, &knobs));
        assert_eq!(off[..3], on[..3], "gate/up, SwiGLU and quantise are untouched");
        let down = on.last().unwrap();
        assert_eq!((down.entry, down.grid, down.block, down.shared), (entry, [grid_x, 30, 1], [256, 1, 1], 0));
        assert!(std::ptr::eq(down.asset, &down::DOWN_SUB16));
        assert_eq!(down.args[..5], off[3].args[..5], "same group tables, destination map and hidden activations");
        assert_eq!(down.args[6], off[3].args[6], "same output rows");
        let mut upstream_layout = layout_words(&off[3].args[5]);
        upstream_layout.extend([0; 3]);
        assert_eq!(layout_words(&down.args[5]), upstream_layout, "upstream's 88-byte layout, tail words zero");
        assert_abi(&on);
    }
}

fn layout_words(a: &A) -> Vec<u64> {
    match a {
        A::Words(w) => w.clone(),
        _ => panic!("layout words"),
    }
}

#[test]
fn the_pcie_pass_strides_four_block_rows_over_its_groups() {
    let knobs = MoeKnobs::mode17();
    let on = plan(0, ExpertTier::Pcie, true, &knobs);
    assert_eq!(on.last().unwrap().grid, [80, 4, 1]);
    // the literal gate/up kernel does not stride: one block row per possible group, as before
    assert_eq!(on[0].entry, "window_moe_gu_16");
    assert_eq!(on[0].grid, plan(0, ExpertTier::Pcie, false, &knobs)[0].grid);
    assert_eq!(plan(1, ExpertTier::Pcie, true, &knobs).last().unwrap().grid, [160, 4, 1]);
    assert_abi(&on);
}

#[test]
fn the_fused_gate_up_of_the_pcie_pass_strides_with_the_switch_and_only_there() {
    let mut knobs = MoeKnobs::mode17();
    knobs.gu_swiglu = true;
    let fused = |tier, down_sub16| plan(0, tier, down_sub16, &knobs)[0].clone();
    assert_eq!(fused(ExpertTier::Pcie, false).grid, [20, 30, 1]);
    assert_eq!(fused(ExpertTier::Pcie, true).grid, [20, 4, 1]);
    assert_eq!(fused(ExpertTier::Vram, true).grid, [20, 30, 1]);
    let on = plan(0, ExpertTier::Pcie, true, &knobs);
    assert_eq!(entries(&on), ["sm120_moe_gu_swiglu_16", "sm120_moe_down_20"]);
    assert_eq!(on[1].grid, [80, 4, 1]);
}
