//! D1 `LELEKA_SM120_DOWN_SUB16`: the routed experts' down projection with upstream's group-strided sub8/sub16 kernel
//! (`native_down_multi_kernel<TD, SUB_DOWN>`, `engine/strata/.../iq_kernels.cu:2130`), formats 20 and 42.
//!
//! Scaffold only (claude/ffn-scaffold). The task fills in the sealed asset `sm120_down_sub16.ptx` (an `AssetSpec` like
//! `sm120::GU_SWIGLU`), its entries `sm120_moe_down_20` / `sm120_moe_down_42`, and the planning in
//! `original_verify_window_moe/plan_expert_groups.rs`, which receives the switch as `ExpertGroupSite::down_sub16`
//! (set by `Planner::expert_groups` from `WindowPolicy::ffn.down_sub16`).
