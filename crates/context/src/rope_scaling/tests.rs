//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn yarn(factor: f64) -> RopeScaling {
    RopeScaling {
        kind: RopeScalingType::YaRN,
        factor,
        ext_factor: 1.0,
        ..RopeScaling::default()
    }
}

#[test]
fn default_is_identity() {
    let d = RopeScaling::default();
    assert_eq!(d.freq_scale(), 1.0);
    assert_eq!(d.mscale(), 1.0);
    assert_eq!(d.kernel_args(64), RopeKernelArgs::default());
    assert_eq!(d.validate(), Ok(()));
}

#[test]
fn mscale_matches_yarn_temperature_for_factor_two() {
    let s = yarn(2.0);
    let want = 1.0 + 0.1 * 2.0f64.ln();
    assert!((s.mscale() - want).abs() < 1e-15);
}

#[test]
fn corr_dims_are_clamped() {
    let s = yarn(2.0);
    let cd = s.corr_dims(4);
    assert!(cd[0] >= 0.0 && cd[1] <= 3.0);
}

#[test]
fn non_finite_values_are_rejected_before_range_checks() {
    let mut s = yarn(2.0);
    s.factor = f64::NAN;
    assert_eq!(s.validate(), Err(RopeScalingError::Factor));
    s = yarn(2.0);
    s.freq_base = f64::INFINITY;
    assert_eq!(s.validate(), Err(RopeScalingError::FreqBase));
    s = yarn(2.0);
    s.beta_slow = f64::NAN;
    assert_eq!(s.validate(), Err(RopeScalingError::Betas));
    s = yarn(2.0);
    s.attn_factor = f64::NAN;
    assert_eq!(s.validate(), Err(RopeScalingError::AttnFactor));
    // none ignores every knob except the base
    let n = RopeScaling {
        factor: f64::NAN,
        beta_fast: -1.0,
        ..RopeScaling::default()
    };
    assert_eq!(n.validate(), Ok(()));
}

#[test]
fn table_is_prefix_stable_and_chunkable() {
    let s = yarn(2.0);
    let big = build_rope_table(64, &s, 300).unwrap();
    let small = build_rope_table(64, &s, 17).unwrap();
    assert_eq!(&big.cos[..small.cos.len()], &small.cos[..]);
    assert_eq!(&big.sin[..small.sin.len()], &small.sin[..]);
    let mut c = vec![0.0; 10 * 32];
    let mut sn = vec![0.0; 10 * 32];
    fill_rope_table(64, &s, 123, &mut c, &mut sn).unwrap();
    assert_eq!(&big.cos[123 * 32..133 * 32], &c[..]);
    assert_eq!(&big.sin[123 * 32..133 * 32], &sn[..]);
}

#[test]
fn position_zero_exposes_mscale() {
    let t = build_rope_table(64, &yarn(2.0), 2).unwrap();
    let ms = yarn(2.0).mscale() as f32;
    assert!(t.row_cos(0).iter().all(|&c| (c - ms).abs() <= f32::EPSILON));
    assert!(t.row_sin(0).iter().all(|&s| s == 0.0));
}

#[test]
fn bad_shapes_and_configs_are_refused() {
    assert_eq!(
        build_rope_table(63, &RopeScaling::default(), 1),
        Err(RopeTableError::NRot(63))
    );
    assert_eq!(
        build_rope_table(0, &RopeScaling::default(), 1),
        Err(RopeTableError::NRot(0))
    );
    let bad = yarn(0.5);
    assert!(matches!(
        build_rope_table(64, &bad, 1),
        Err(RopeTableError::Config(RopeScalingError::Factor))
    ));
    let mut c = vec![0.0; 33];
    let mut s = vec![0.0; 33];
    assert_eq!(
        fill_rope_table(64, &RopeScaling::default(), 0, &mut c, &mut s),
        Err(RopeTableError::BufferLength)
    );
}

#[test]
fn table_bytes_for_charter_contexts() {
    assert_eq!(rope_table_bytes(64, 524_288), Some(134_217_728));
    assert_eq!(rope_table_bytes(64, 262_144), Some(67_108_864));
}

#[test]
fn setup_resolution_matches_setup_py() {
    use RopeScalingType::{Linear, YaRN};
    let nn = Some(RopeScalingType::None);
    let t = TRAINED_CONTEXT;
    assert_eq!(setup_resolve_rope(t, None, None, t), Ok(None));
    assert_eq!(setup_resolve_rope(t, nn, None, t), Ok(None));
    assert_eq!(
        setup_resolve_rope(t, None, Some(2.0), t),
        Err(SetupRopeError::ScaleWithoutMethod)
    );
    assert_eq!(
        setup_resolve_rope(t, Some(Linear), None, t),
        Ok(Some((Linear, 1.0)))
    );
    assert_eq!(
        setup_resolve_rope(524_288, None, None, t),
        Ok(Some((YaRN, 2.0)))
    );
    assert_eq!(
        setup_resolve_rope(393_216, None, None, t),
        Ok(Some((YaRN, 1.5)))
    );
    assert_eq!(
        setup_resolve_rope(524_288, Some(Linear), Some(3.0), t),
        Ok(Some((Linear, 3.0)))
    );
    assert_eq!(
        setup_resolve_rope(524_288, nn, None, t),
        Err(SetupRopeError::NoneBeyondTrained)
    );
}

#[test]
fn knob_resolution_follows_generate_cpp() {
    // flag absent everywhere: stock model
    let r = resolve_rope_scaling(&RopeKnobs::default(), &ModelRopeKeys::default()).unwrap();
    assert_eq!(r.scaling, RopeScaling::default());
    assert!(!r.inert_knobs_ignored);

    // yarn factor 2: ext auto = 1
    let k = RopeKnobs {
        scaling: Some(RopeScalingType::YaRN),
        rope_scale: 2.0,
        ..RopeKnobs::default()
    };
    let r = resolve_rope_scaling(&k, &ModelRopeKeys::default()).unwrap();
    assert_eq!(r.scaling.kind, RopeScalingType::YaRN);
    assert_eq!(r.scaling.factor, 2.0);
    assert_eq!(r.scaling.ext_factor, 1.0);

    // linear: ext auto = 0
    let k = RopeKnobs {
        scaling: Some(RopeScalingType::Linear),
        rope_scale: 2.0,
        ..RopeKnobs::default()
    };
    assert_eq!(
        resolve_rope_scaling(&k, &ModelRopeKeys::default())
            .unwrap()
            .scaling
            .ext_factor,
        0.0
    );

    // model file supplies defaults; an explicit none opts out and notes the dropped knobs
    let model = ModelRopeKeys {
        scaling_type: Some("yarn".into()),
        factor: 2.0,
        freq_base: 5e6,
        orig_ctx: 131_072.0,
    };
    let r = resolve_rope_scaling(&RopeKnobs::default(), &model).unwrap();
    assert_eq!(r.scaling.kind, RopeScalingType::YaRN);
    assert_eq!(r.scaling.factor, 2.0);
    assert_eq!(r.scaling.freq_base, 5e6);
    assert_eq!(r.scaling.orig_ctx, 131_072.0);
    let k = RopeKnobs {
        scaling: Some(RopeScalingType::None),
        rope_scale: 2.0,
        ..RopeKnobs::default()
    };
    let r = resolve_rope_scaling(&k, &model).unwrap();
    assert_eq!(r.scaling.kind, RopeScalingType::None);
    assert_eq!(r.scaling.freq_base, 5e6);
    assert_eq!(r.scaling.factor, 1.0);
    assert!(r.inert_knobs_ignored);

    // refusals
    let bad_scale = RopeKnobs {
        rope_scale: 0.5,
        ..RopeKnobs::default()
    };
    assert_eq!(
        resolve_rope_scaling(&bad_scale, &model),
        Err(RopeKnobError::ScaleBelowOne)
    );
    let nan = RopeKnobs {
        yarn_beta_fast: f64::NAN,
        ..RopeKnobs::default()
    };
    assert_eq!(
        resolve_rope_scaling(&nan, &model),
        Err(RopeKnobError::NotFinite)
    );
    let base1 = RopeKnobs {
        rope_freq_base: 1.0,
        ..RopeKnobs::default()
    };
    assert_eq!(
        resolve_rope_scaling(&base1, &model),
        Err(RopeKnobError::FreqBase)
    );
    let neg = RopeKnobs {
        yarn_attn_factor: 0.0,
        ..RopeKnobs::default()
    };
    assert_eq!(resolve_rope_scaling(&neg, &model), Err(RopeKnobError::Knob));
    let weird = ModelRopeKeys {
        scaling_type: Some("longrope".into()),
        ..ModelRopeKeys::default()
    };
    assert_eq!(
        resolve_rope_scaling(&RopeKnobs::default(), &weird),
        Err(RopeKnobError::ModelType("longrope".into()))
    );
    // a resolved factor that is fine per-flag but invalid as a whole
    let k = RopeKnobs {
        scaling: Some(RopeScalingType::YaRN),
        rope_scale: 2.0,
        rope_freq_scale: 1e6,
        ..RopeKnobs::default()
    };
    assert_eq!(
        resolve_rope_scaling(&k, &ModelRopeKeys::default()),
        Err(RopeKnobError::Invalid(RopeScalingError::Mscale))
    );
}
