//! Pins the Mode17 values derived for the Original serve path: pack expert bank and footprint switches, blob sizes,
//! rope theta scale, MTP policies, sampler path flags, request parameter mapping and the geometry and prefill carve.

#[cfg(test)]
use super::legacy_footprint_from;
use super::{
    Error, ExpertBlobSizes, OriginalMtpGrVariant, RopeConstants, SamplerPath, driver_sampler_params, greedy_params,
    legacy_footprint, mtp_full_policy, mtp_pack_experts_needed, mtp_scalar_policy, prefill_layout_options,
    sampler_path, verify_geometry,
};
#[test]
fn the_pack_expert_bank_is_needed_only_without_an_rt_directory() {
    // pack-driven draft (no RT directory): the pack's experts are the draft layer's experts
    let settings = crate::settings::Settings::from_environment();
    assert!(mtp_pack_experts_needed(false, &settings));
    // RT-directory draft (the product): it streams its own experts; the default environment holds no second copy
    if !legacy_footprint(&settings) {
        assert!(!mtp_pack_experts_needed(true, &settings));
    }
}
#[test]
fn the_legacy_footprint_switch_is_off_unless_asked_for() {
    assert!(!legacy_footprint_from(None));
    assert!(!legacy_footprint_from(Some("")));
    assert!(!legacy_footprint_from(Some("0")));
    assert!(!legacy_footprint_from(Some("off")));
    assert!(legacy_footprint_from(Some("1")));
    assert!(legacy_footprint_from(Some(" on ")));
}

use leleka_context::rope_scaling::RopeKernelArgs;

fn flash() -> leleka_cuda_driver::Dims {
    leleka_cuda_driver::FLASH_NEXT.geometry.dims()
}
fn blobs() -> ExpertBlobSizes {
    let roles = (0..48).map(|l| [700_000 + 4096 * l, 700_000, 900_000]).collect();
    ExpertBlobSizes::from_layer_bytes(flash(), roles).unwrap()
}

#[test]
fn blob_sizes_are_whole_sixteen_byte_units_and_track_the_maxima() {
    let sizes = blobs();
    assert_eq!(sizes.blob_bytes(0), Some(2_300_000));
    assert_eq!(sizes.blob_bytes(47), Some((700_000 + 4096 * 47 + 700_000 + 900_000 + 15) & !15));
    assert_eq!(sizes.blob_bytes(48), None);
    assert_eq!(sizes.max_blob(), sizes.blob_bytes(47).unwrap());
    assert_eq!(sizes.gate_up_max(), 700_000 + 4096 * 47 + 700_000);
    assert_eq!(sizes.down_max(), 900_000);
    assert!((0..48).all(|l| sizes.blob_bytes(l).unwrap().is_multiple_of(16)));
    assert!(sizes.layout().is_ok());
    let mut zero = vec![[1usize; 3]; 48];
    zero[3][0] = 0;
    assert_eq!(ExpertBlobSizes::from_layer_bytes(flash(), zero).err(), Some(Error::InvalidDimension));
    let huge = vec![[usize::MAX, 1, 1]; 48];
    assert_eq!(ExpertBlobSizes::from_layer_bytes(flash(), huge).err(), Some(Error::Overflow));
    let short = vec![[1usize; 3]; 40];
    assert_eq!(ExpertBlobSizes::from_layer_bytes(flash(), short).err(), Some(Error::InvalidDimension));
}

#[test]
fn theta_scale_is_powf_of_the_frequency_base_over_the_rotation_width() {
    let identity = RopeConstants::from_parts(1e7, RopeKernelArgs::default());
    assert_eq!(identity.theta_scale, 1e7f32.powf(-2.0 / 64.0));
    assert_eq!((identity.freq_scale, identity.corr_low, identity.corr_high), (1.0, 0.0, 0.0));
    assert_eq!((identity.ext_factor, identity.magnitude), (0.0, 1.0));
    let scaled = RopeConstants::from_parts(
        1e7,
        RopeKernelArgs { freq_scale: 0.5, corr_low: 3.0, corr_high: 40.0, ext_factor: 1.0, attn_factor: 1.07 },
    );
    let kv = scaled.draft_kv();
    assert_eq!(kv.theta_scale, scaled.theta_scale);
    assert_eq!((kv.freq_scale, kv.corr_low, kv.corr_high, kv.ext_factor, kv.mscale), (0.5, 3.0, 40.0, 1.0, 1.07));
    assert!(!kv.disabled && !kv.hybrid && !kv.q4 && !kv.rotated && !kv.alternate_f16);
    assert!(!kv.rope_table_enabled && !kv.multimodal_positions && kv.mode == 0);
    let rope = scaled.verify_rope();
    assert_eq!((rope.theta_scale, rope.magnitude), (scaled.theta_scale, 1.07));
    assert!(rope.positions.is_none() && rope.angles.is_none());
}

#[test]
fn mtp_policies_stay_inside_the_closed_profile_and_share_one_kv_policy() {
    let rope = RopeConstants::from_parts(1e7, RopeKernelArgs::default());
    let full = mtp_full_policy(&rope, &crate::settings::Settings::from_environment().serve);
    let scalar = mtp_scalar_policy(&rope);
    assert!(full.native_router && full.native_combine && full.native_shared_scalar && full.native_final_gr);
    assert!(!full.old_grouped_s2 && !full.fp32_final_gr && full.coupled_j.is_none() && full.legacy_router_mode == 0);
    assert!(!full.chain_pipeline, "the chain pipeline is opt-in");
    assert!(!full.check_merge, "the merged draft checks are opt-in");
    assert!(full.gr == OriginalMtpGrVariant::Plain && scalar.gr == OriginalMtpGrVariant::Plain);
    assert!(!scalar.per_group_sync);
    assert_eq!(full.kv.theta_scale, scalar.kv.theta_scale);
}

#[test]
fn sampler_path_follows_the_two_environment_flags_with_old_taking_precedence() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned())
    };
    assert_eq!(sampler_path(env(&[])), SamplerPath::Split);
    assert_eq!(sampler_path(env(&[("STRATA_SAMPLER_ONE_BLOCK", "1")])), SamplerPath::OneBlock);
    assert_eq!(sampler_path(env(&[("STRATA_OLD_SAMPLER", "1"), ("STRATA_SAMPLER_ONE_BLOCK", "1")])), SamplerPath::Old);
    assert_eq!(sampler_path(env(&[("STRATA_OLD_SAMPLER", "0")])), SamplerPath::Split);
    assert_eq!(sampler_path(env(&[("STRATA_OLD_SAMPLER", "")])), SamplerPath::Split);
}

#[test]
fn request_params_map_field_for_field() {
    let reference = leleka_sampler_ref::chain::SamplerParams {
        top_k: 33,
        top_p: 0.8,
        min_p: 0.05,
        temperature: 0.7,
        min_keep: 2,
        penalty_last_n: 64,
        penalty_repeat: 1.1,
        penalty_freq: 0.2,
        penalty_present: -0.3,
        seed: 99,
        counter: 7,
        greedy: false,
    };
    let driver = driver_sampler_params(&reference);
    assert_eq!((driver.top_k, driver.top_p, driver.min_p, driver.temperature), (33, 0.8, 0.05, 0.7));
    assert_eq!((driver.min_keep, driver.penalty_last_n, driver.penalty_repeat), (2, 64, 1.1));
    assert_eq!((driver.penalty_freq, driver.penalty_present, driver.seed, driver.counter), (0.2, -0.3, 99, 7));
    assert!(!driver.greedy);
    assert!(driver.validate().is_ok());
    let greedy = greedy_params(5);
    assert!(greedy.greedy && greedy.temperature == 0.0 && greedy.seed == 5);
    assert!(greedy.validate().is_ok());
}

#[test]
fn geometry_and_prefill_carve_close_for_the_selected_capacities_and_contexts() {
    for max_t in [2usize, 6, 8] {
        for cells in [262_144usize, 524_288] {
            let g = verify_geometry((max_t, cells), &blobs(), 16).unwrap();
            assert_eq!((g.max_t, g.max_cells, g.vocabulary), (max_t, cells, 248_320));
            assert!(g.max_expert_blob >= 2_000_000);
        }
    }
    assert!(verify_geometry((1, 262_144), &blobs(), 16).is_err(), "Verifier::init refuses a one-row window");
    assert!(verify_geometry((9, 262_144), &blobs(), 16).is_err());
    for capacity in [256usize, 1024, 8192] {
        let options = prefill_layout_options(capacity, 262_144, &blobs());
        let layout = options.carve().expect("carve");
        assert_eq!(layout.capacity, capacity);
        // the four INT8 staging runs the resident QSA transport requires, byte for byte
        let runs = leleka_cuda_driver::ServingContext::trained().geometry.stage_runs().unwrap();
        let want = [("kv_k_q", runs[0]), ("kv_v_q", runs[1]), ("kv_k_scale", runs[2]), ("kv_v_scale", runs[3])];
        for (name, bytes) in want {
            let span = layout.span(leleka_cuda_driver::PrefillPhase::Common, name).expect(name);
            assert_eq!(span.bytes, bytes, "{name}");
        }
        assert!(layout.separately_owned_bytes == 0);
    }
}
