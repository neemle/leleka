//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

const GIB: u64 = 1 << 30;

fn req(slots: u64, ctx: u64, fmt: KvFormat, vram: u64) -> ContextRequest {
    ContextRequest::new(slots, ctx, fmt, vram)
}

#[test]
fn two_by_256k_needs_no_scaling_one_by_512k_needs_yarn_2() {
    let a = resolve_context(&req(2, 262_144, KvFormat::Q4_0, 32 * GIB)).unwrap();
    assert!(!a.rope_active);
    assert_eq!(a.total_cells, 524_288);
    assert_eq!(a.rope_table_rows, 262_144);
    let b = resolve_context(&req(1, 524_288, KvFormat::Q4_0, 32 * GIB)).unwrap();
    assert!(b.rope_active);
    assert_eq!(b.rope.kind, RopeScalingType::YaRN);
    assert_eq!(b.rope.factor, 2.0);
    assert_eq!(b.rope.ext_factor, 1.0);
    assert_eq!(b.total_cells, 524_288);
    assert_eq!(b.rope_table_bytes, 134_217_728);
    // identical planner view of the KV: same total cells; the state differs by the slot count
    assert_eq!(a.plan.kv_bytes, b.plan.kv_bytes);
    assert_eq!(a.plan.state_bytes, 2 * b.plan.state_bytes);
}

#[test]
fn int8_does_not_close_on_the_default_pool_but_does_on_32_gib() {
    let small = resolve_context(&req(1, 524_288, KvFormat::Int8, 5_943_000_000)).unwrap_err();
    assert!(small.is_planner_rejection());
    assert!(
        small
            .to_string()
            .starts_with("max-context 524288 needs 6962774016 B of the 5943000000 B VRAM pool")
    );
    assert!(resolve_context(&req(1, 524_288, KvFormat::Int8, 32 * GIB)).is_ok());
}

#[test]
fn explicit_none_past_trained_is_refused() {
    let mut r = req(1, 524_288, KvFormat::Q4_0, 32 * GIB);
    r.rope_scaling = Some(RopeScalingType::None);
    assert_eq!(
        resolve_context(&r),
        Err(PolicyError::Setup(SetupRopeError::NoneBeyondTrained))
    );
    // per-slot, not total: 2 x 256K with explicit none is fine
    let mut r = req(2, 262_144, KvFormat::Q4_0, 32 * GIB);
    r.rope_scaling = Some(RopeScalingType::None);
    assert!(resolve_context(&r).is_ok());
}

#[test]
fn stray_scale_inside_trained_range_is_refused() {
    let mut r = req(2, 262_144, KvFormat::Q4_0, 32 * GIB);
    r.rope_scale = Some(2.0);
    assert_eq!(
        resolve_context(&r),
        Err(PolicyError::Setup(SetupRopeError::ScaleWithoutMethod))
    );
}

#[test]
fn explicit_method_and_factor_are_kept_verbatim() {
    let mut r = req(1, 524_288, KvFormat::Q4_0, 32 * GIB);
    r.rope_scaling = Some(RopeScalingType::Linear);
    r.rope_scale = Some(3.0);
    let e = resolve_context(&r).unwrap();
    assert_eq!(e.rope.kind, RopeScalingType::Linear);
    assert_eq!(e.rope.factor, 3.0);
    assert_eq!(e.rope.ext_factor, 0.0);
}

#[test]
fn request_errors() {
    assert_eq!(
        resolve_context(&req(0, 1, KvFormat::Int8, GIB)),
        Err(PolicyError::ZeroSlots)
    );
    assert_eq!(
        resolve_context(&req(1, 0, KvFormat::Int8, GIB)),
        Err(PolicyError::ZeroContext)
    );
    assert!(matches!(
        resolve_context(&req(1, 524_289, KvFormat::Int8, 64 * GIB)),
        Err(PolicyError::ContextTooLarge { .. })
    ));
    let mut r = req(1, 262_144, KvFormat::Int8Keyless, 32 * GIB);
    assert_eq!(
        resolve_context(&r),
        Err(PolicyError::ExperimentalKvFormat(KvFormat::Int8Keyless))
    );
    r.allow_experimental = true;
    assert!(resolve_context(&r).is_ok());
    // slot multiplication overflow is reported, not wrapped
    assert_eq!(
        resolve_context(&req(u64::MAX, 2, KvFormat::Int8, GIB)),
        Err(PolicyError::Plan(PlanError::Overflow))
    );
}

#[test]
fn bad_rope_knobs_are_refused() {
    let mut r = req(1, 524_288, KvFormat::Q4_0, 32 * GIB);
    r.rope_knobs.yarn_beta_fast = f64::NAN;
    assert_eq!(
        resolve_context(&r),
        Err(PolicyError::Rope(RopeKnobError::NotFinite))
    );
}

#[test]
fn state_scales_with_slots_and_override_is_respected() {
    let one = resolve_context(&req(1, 65_536, KvFormat::Int8, 12_000_000_000)).unwrap();
    let two = resolve_context(&req(2, 65_536, KvFormat::Int8, 12_000_000_000)).unwrap();
    assert_eq!(two.plan.state_bytes, 2 * one.plan.state_bytes);
    let mut r = req(2, 65_536, KvFormat::Int8, 12_000_000_000);
    r.vram.state_bytes_per_slot = Some(1);
    assert_eq!(resolve_context(&r).unwrap().plan.state_bytes, 2);
}

#[test]
fn advisory_flags_the_indexer_term_gap() {
    // Q4_0 1 x 512K on 8 GB: planner is the judge; the advisory only annotates
    let e = resolve_context(&req(1, 524_288, KvFormat::Q4_0, 6_100_000_000));
    if let Ok(e) = e {
        assert_eq!(
            e.engine_estimate_exceeds_pool,
            e.engine_estimate.total > e.plan.vram_budget
        );
    }
}
