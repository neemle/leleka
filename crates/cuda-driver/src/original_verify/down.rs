//! D1 `LELEKA_SM120_DOWN_SUB16`: the routed experts' down projection with upstream's group-strided sub8/sub16 kernel
//! (`native_down_multi_kernel<TD, SUB_DOWN>`, `Strata 41cf05a0, .../iq_kernels.cu:2130`), formats 20 and 42.
//!
//! `sm120_down_sub16.cu` computes the same floats as `window_moe_down_<T>` of `original_verify_window_moe_experts.cu`
//! (the model-free probe `tools/decode-sm120/sm120_probe.cpp down` compares them byte for byte), with 8 (IQ4_NL) or 16
//! (Q2_0) lanes a row instead of a 32-lane warp, so 32 or 16 rows a 256-thread block, and with `grid.y` striding over
//! the groups, so the PCIe pass, which has a few groups at most, launches `PCIE_GROUP_ROWS` block rows instead of one
//! per possible group. The planning is in `original_verify_window_moe/plan_expert_groups.rs`
//! (`ExpertGroupSite::down_sub16`, set from `WindowPolicy::ffn.down_sub16`); this file owns the asset and the formats.
//!
//! Only `n_ff == 640` (twenty q8_1 blocks of hidden activations an entry) is written: any other layer keeps
//! `window_moe_down_<T>`, as upstream's own launcher falls back to the warp rows there.
use super::kernels::AssetSpec;

/// The kernels of `sm120_down_sub16.cu`, by down format: `DOWN_SUB16_TYPES[i]` launches `E_DOWN_SUB16[i]`.
pub(crate) const E_DOWN_SUB16: [&str; 2] = ["sm120_moe_down_20", "sm120_moe_down_42"];
/// The ggml down types `E_DOWN_SUB16` covers (IQ4_NL and Q2_0), in the same order.
pub(crate) const DOWN_SUB16_TYPES: [u32; 2] = [20, 42];
/// Output rows a 256-thread block covers, in the order of `DOWN_SUB16_TYPES`: 8 lanes a row (32 rows) for IQ4_NL, 16
/// lanes a row (16 rows) for Q2_0.
const ROWS_PER_BLOCK: [usize; 2] = [32, 16];
/// The hidden width the sub-warp rows are written for (`hb == 20` in upstream's kernel).
pub(crate) const DOWN_SUB16_N_FF: usize = 640;
/// Block rows of the PCIe pass (`Verifier::kPcieGroupRows`, `verify.cpp:2180`): its few groups are strided over them.
pub(crate) const PCIE_GROUP_ROWS: u32 = 4;

/// `sm120_down_sub16.cu`, sealed by `scripts/gpu-bringup/seal_pins.py` (extra-seal-plan.json, group sm120-decode).
pub(crate) static DOWN_SUB16: AssetSpec = AssetSpec {
    name: "sm120_down_sub16.ptx",
    ptx: concat!(include_str!("../sm120_down_sub16.ptx"), "\0").as_bytes(),
    sha: [
        50, 8, 187, 215, 129, 64, 194, 59, 76, 73, 11, 187, 198, 181, 140, 241, 194, 35, 19, 73, 85, 37, 59, 124, 1,
        118, 79, 42, 128, 32, 14, 79,
    ],
    entries: &E_DOWN_SUB16,
    unsealed: "Original verifier asset unsealed: sm120_down_sub16.ptx (DOWN_SUB16 group-strided sub-warp expert down)",
};

/// The kernel of the sub-warp down projection for one layer's down format and hidden width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DownSub16 {
    pub entry: &'static str,
    pub rows_per_block: usize,
}

/// The sub-warp kernel for down type `d_type` at hidden width `n_ff`, when there is one.
pub(crate) fn kernel_for(d_type: u32, n_ff: usize) -> Option<DownSub16> {
    let at = DOWN_SUB16_TYPES.iter().position(|t| *t == d_type)?;
    (n_ff == DOWN_SUB16_N_FF).then_some(DownSub16 { entry: E_DOWN_SUB16[at], rows_per_block: ROWS_PER_BLOCK[at] })
}

/// The asset the window preloads before capture (none when `DOWN_SUB16` is off).
pub(crate) fn assets(down_sub16: bool) -> Vec<&'static AssetSpec> {
    if down_sub16 { vec![&DOWN_SUB16] } else { Vec::new() }
}

#[cfg(test)]
#[path = "original_verify_window_down/tests.rs"]
mod tests;
