//! Independent literal configuration cases. These prove typed-contract
//! acceptance/refusal only, never archive integrity or actual model readiness.
use leleka_backend_api::{
    ContractError, InferenceMode, KarExpertLoad, KarPrefillMode, LoadedModel, ModelDescriptor,
    RuntimeConfig,
};

const MODEL_DIGEST: &str =
    "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const MODE_DIGEST: &str = "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

fn config(mode: InferenceMode, consent: bool) -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: 1,
        inference_mode: mode,
        gpu_memory_limit_bytes: Some(67_108_864),
        allow_experimental: consent,
    }
}

fn ple() -> InferenceMode {
    InferenceMode::ExperimentalKarPle {
        profile_id: "qwen-iq3s-ple-l2-gpu64-v1".to_owned(),
    }
}

fn experts() -> KarExpertLoad {
    KarExpertLoad {
        bundle_directory: "/immutable/models/qwen-kar-v1".to_owned(),
        archive_file: "experts.kar".to_owned(),
        binding_file: "experts.binding.json".to_owned(),
        provenance_file: "experts.kar.provenance.json".to_owned(),
        levels: 2,
        cache_mib: 64,
        prefill_mode: KarPrefillMode::DecodeOnly,
    }
}

fn model() -> ModelDescriptor {
    ModelDescriptor {
        family: "qwen4exp".to_owned(),
        architecture: "flash-next".to_owned(),
        artifact_digest: MODEL_DIGEST.to_owned(),
        weight_format: "gguf:iq3_s".to_owned(),
    }
}

fn loaded(mode: InferenceMode) -> LoadedModel {
    LoadedModel {
        handle: "load-17".to_owned(),
        descriptor: model(),
        load_config_version: 1,
        effective_mode: mode,
        mode_identity_digest: MODE_DIGEST.to_owned(),
    }
}

#[test]
fn explicit_native_consent_never_selects_an_experimental_mode() {
    for consent in [false, true] {
        let request = config(InferenceMode::Native, consent);
        assert_eq!(request.validate(), Ok(()));
        assert_eq!(request.inference_mode, InferenceMode::Native);
        assert_eq!(
            loaded(InferenceMode::Native).validate_for_load(&model(), &request),
            Ok(())
        );
    }
}

#[test]
fn legacy_adapter_admits_native_only_and_refuses_ambiguous_consent() {
    for budget in [None, Some(1), Some(67_108_864)] {
        assert_eq!(
            RuntimeConfig::legacy_native(budget, false),
            Ok(RuntimeConfig {
                load_config_version: 1,
                inference_mode: InferenceMode::Native,
                gpu_memory_limit_bytes: budget,
                allow_experimental: false,
            })
        );
        assert_eq!(
            RuntimeConfig::legacy_native(budget, true),
            Err(ContractError::InvalidField("legacy_experimental_mode"))
        );
    }
}

#[test]
fn explicit_ple_requires_consent_version_and_nonzero_requested_budget() {
    assert_eq!(config(ple(), true).validate(), Ok(()));
    assert_eq!(
        config(ple(), false).validate(),
        Err(ContractError::InvalidField("experimental_permission"))
    );
    for version in [0, 2, u16::MAX] {
        let mut request = config(ple(), true);
        request.load_config_version = version;
        assert_eq!(
            request.validate(),
            Err(ContractError::InvalidField("load_config_version"))
        );
    }
    for mode in [InferenceMode::Native, ple()] {
        let mut request = config(mode, true);
        request.gpu_memory_limit_bytes = Some(0);
        assert_eq!(
            request.validate(),
            Err(ContractError::InvalidField("gpu_memory_limit_bytes"))
        );
        request.gpu_memory_limit_bytes = None;
        assert_eq!(request.validate(), Ok(()));
    }
}

fn ple_config(profile: &str) -> RuntimeConfig {
    config(
        InferenceMode::ExperimentalKarPle {
            profile_id: profile.to_owned(),
        },
        true,
    )
}

#[test]
fn sec_uc170_ple_profile_id_is_bounded_syntax_not_a_path_or_qualification() {
    // [SEC][UC-170] accepted syntax does not establish registry membership.
    for profile in ["a", "qwen-ple_l2.v1", &"a".repeat(128)] {
        assert_eq!(ple_config(profile).validate(), Ok(()));
    }
    let refused = [
        "",
        ".",
        "..",
        "../ple",
        "/ple",
        "a/b",
        "a\\b",
        "a b",
        "a\n",
        "a\0",
        "пле",
        &"a".repeat(129),
    ];
    for profile in refused {
        assert_eq!(
            ple_config(profile).validate(),
            Err(ContractError::InvalidField("profile_id"))
        );
    }
}

#[test]
fn expert_mode_requires_its_own_seven_field_shape_and_consent() {
    for levels in [1, 2, 8] {
        for prefill in [KarPrefillMode::DecodeOnly, KarPrefillMode::AllRoutedBatched] {
            let mut selection = experts();
            selection.levels = levels;
            selection.prefill_mode = prefill;
            let mode = InferenceMode::ExperimentalKarExperts(selection);
            assert_eq!(config(mode.clone(), true).validate(), Ok(()));
            assert_eq!(
                config(mode, false).validate(),
                Err(ContractError::InvalidField("experimental_permission"))
            );
        }
    }
    for levels in [0, 9, u8::MAX] {
        let mut selection = experts();
        selection.levels = levels;
        assert_eq!(
            config(InferenceMode::ExperimentalKarExperts(selection), true).validate(),
            Err(ContractError::InvalidField("levels"))
        );
    }
    let mut selection = experts();
    selection.cache_mib = 0;
    assert_eq!(
        config(InferenceMode::ExperimentalKarExperts(selection), true).validate(),
        Err(ContractError::InvalidField("cache_mib"))
    );
}

#[test]
fn sec_uc170_expert_names_and_missing_fields_are_rejected() {
    // [SEC][UC-170] these are syntax cases; bundle trust remains loader-owned.
    for field in ["archive_file", "binding_file", "provenance_file"] {
        for invalid in ["", ".", "..", "../x", "/x", "x/y", "x\\y", "x\0"] {
            let mut selection = experts();
            match field {
                "archive_file" => selection.archive_file = invalid.to_owned(),
                "binding_file" => selection.binding_file = invalid.to_owned(),
                _ => selection.provenance_file = invalid.to_owned(),
            }
            assert_eq!(
                config(InferenceMode::ExperimentalKarExperts(selection), true).validate(),
                Err(ContractError::InvalidField(field))
            );
        }
    }
    for invalid in ["", "/model\n", &"a".repeat(4097)] {
        let mut selection = experts();
        selection.bundle_directory = invalid.to_owned();
        assert_eq!(
            config(InferenceMode::ExperimentalKarExperts(selection), true).validate(),
            Err(ContractError::InvalidField("bundle_directory"))
        );
    }
}

fn loaded_modes() -> [InferenceMode; 3] {
    [
        InferenceMode::Native,
        ple(),
        InferenceMode::ExperimentalKarExperts(experts()),
    ]
}

/// Every requested mode against every effective mode: only the same mode is accepted.
fn assert_only_the_requested_mode_is_accepted() {
    let modes = loaded_modes();
    for (requested_index, requested_mode) in modes.iter().enumerate() {
        let request = config(requested_mode.clone(), true);
        for (effective_index, effective_mode) in modes.iter().enumerate() {
            assert_eq!(
                loaded(effective_mode.clone()).validate_for_load(&model(), &request),
                if requested_index == effective_index {
                    Ok(())
                } else {
                    Err(ContractError::InvalidField("loaded_inference_mode"))
                }
            );
        }
    }
}

fn assert_refused_as_mode(result: &LoadedModel, request: &RuntimeConfig) {
    assert_eq!(
        result.validate_for_load(&model(), request),
        Err(ContractError::InvalidField("loaded_inference_mode"))
    );
}

#[test]
fn sec_uc170_loaded_modes_cannot_silently_fall_back_or_change_profile() {
    // [SEC][UC-170] one exact requested/effective discriminator per load.
    assert_only_the_requested_mode_is_accepted();
    let request = config(ple(), true);
    let mut result = loaded(ple());
    result.effective_mode = InferenceMode::ExperimentalKarPle {
        profile_id: "different-profile".to_owned(),
    };
    assert_refused_as_mode(&result, &request);
    result = loaded(ple());
    result.load_config_version = 2;
    assert_refused_as_mode(&result, &request);
}

fn assert_refused_as(result: &LoadedModel, request: &RuntimeConfig, field: &'static str) {
    assert_eq!(
        result.validate_for_load(&model(), request),
        Err(ContractError::InvalidField(field))
    );
}

fn loaded_with_substituted(field: &str) -> LoadedModel {
    let mut result = loaded(ple());
    match field {
        "family" => result.descriptor.family = "other-family".to_owned(),
        "architecture" => result.descriptor.architecture = "other-arch".to_owned(),
        "artifact_digest" => result.descriptor.artifact_digest = MODE_DIGEST.to_owned(),
        _ => result.descriptor.weight_format = "kar:other".to_owned(),
    }
    result
}

#[test]
fn sec_uc170_loaded_identity_handle_and_digest_cannot_be_substituted() {
    // [SEC][UC-170] literal digests are syntax fixtures, not verified artifacts.
    let request = config(ple(), true);
    for field in ["family", "architecture", "artifact_digest", "weight_format"] {
        assert_refused_as(
            &loaded_with_substituted(field),
            &request,
            "loaded_model_identity",
        );
    }
    for invalid in ["", "load\0", "load\n"] {
        let mut result = loaded(ple());
        result.handle = invalid.to_owned();
        assert_refused_as(&result, &request, "loaded_handle");
    }
    let bad_digests = [
        "",
        "sha256:abc",
        "sha512:abcdef",
        &format!("sha256:{}", "g".repeat(64)),
        &format!("sha256:{}", "a".repeat(65)),
    ];
    for invalid in bad_digests {
        let mut result = loaded(ple());
        result.mode_identity_digest = invalid.to_owned();
        assert_refused_as(&result, &request, "mode_identity_digest");
    }
}

#[test]
fn sec_uc170_loaded_expert_parameters_must_equal_every_requested_field() {
    // [SEC][UC-170] a valid alternative recipe cannot substitute for this load.
    let request = config(InferenceMode::ExperimentalKarExperts(experts()), true);
    for field in 0..7 {
        let mut different = experts();
        match field {
            0 => different.bundle_directory = "/immutable/other-bundle".to_owned(),
            1 => different.archive_file = "other.kar".to_owned(),
            2 => different.binding_file = "other.binding.json".to_owned(),
            3 => different.provenance_file = "other.provenance.json".to_owned(),
            4 => different.levels = 3,
            5 => different.cache_mib = 65,
            _ => different.prefill_mode = KarPrefillMode::AllRoutedBatched,
        }
        let effective = InferenceMode::ExperimentalKarExperts(different);
        assert_eq!(config(effective.clone(), true).validate(), Ok(()));
        assert_eq!(
            loaded(effective).validate_for_load(&model(), &request),
            Err(ContractError::InvalidField("loaded_inference_mode"))
        );
    }
}
