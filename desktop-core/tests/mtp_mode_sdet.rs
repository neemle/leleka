//! Independent literal MTP selection checks. No backend, artifacts, device or
//! readiness fixture is constructed; these checks cover configuration and wire identity.
use leleka_backend_api::{
    ContractError, InferenceMode, LoadedModel, ModelDescriptor, RuntimeConfig,
};
use prost::Message;
use strata_desktop_core::runtime_rpc::{
    config_from_proto, config_to_proto, descriptor_to_proto, loaded_to_proto, mode_to_proto, proto,
};

const NATIVE_MTP: &str = "qwen4exp-native-mtp-v1";
const KAR_MTP: &str = "qwen4exp-kar-ple-mtp-v1";

fn mode(profile: &str) -> InferenceMode {
    InferenceMode::ExperimentalMtp {
        profile_id: profile.to_owned(),
    }
}

fn config(profile: &str) -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: 1,
        inference_mode: mode(profile),
        gpu_memory_limit_bytes: Some(67_108_864),
        allow_experimental: true,
    }
}

fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        family: "qwen4exp".into(),
        architecture: "flash-next".into(),
        artifact_digest: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            .into(),
        weight_format: "gguf:iq3_s".into(),
    }
}

#[test]
fn mtp_two_profiles_preserve_literal_tag_four_and_exact_config() {
    for (profile, literal) in [
        (
            NATIVE_MTP,
            b"\x22\x18\x0a\x16qwen4exp-native-mtp-v1".as_slice(),
        ),
        (
            KAR_MTP,
            b"\x22\x19\x0a\x17qwen4exp-kar-ple-mtp-v1".as_slice(),
        ),
    ] {
        let expected = config(profile);
        assert_eq!(expected.validate(), Ok(()));
        assert_eq!(
            mode_to_proto(&expected.inference_mode).encode_to_vec(),
            literal
        );
        let wire = config_to_proto(&expected);
        let decoded = proto::LoadConfig::decode(wire.encode_to_vec().as_slice()).unwrap();
        assert_eq!(config_from_proto(&decoded).unwrap(), expected);
    }
}

#[test]
fn mtp_both_profiles_require_explicit_experimental_permission() {
    for profile in [NATIVE_MTP, KAR_MTP] {
        let mut denied = config(profile);
        denied.allow_experimental = false;
        assert_eq!(
            denied.validate(),
            Err(ContractError::InvalidField("experimental_permission"))
        );
        let failure = config_from_proto(&config_to_proto(&denied)).unwrap_err();
        assert_eq!(failure.code(), tonic::Code::InvalidArgument);
        assert_eq!(failure.message(), "invalid_load_config");
    }
}

#[test]
fn mtp_profile_allowlist_refuses_unknown_paths_and_near_matches() {
    for profile in [
        "",
        "unknown-profile-v1",
        "/models/qwen4exp-native-mtp-v1",
        "../qwen4exp-native-mtp-v1",
        "Qwen4exp-native-mtp-v1",
        "qwen4exp-native-mtp-v1-extra",
        "qwen4exp-kar-ple-mtp-v1 ",
    ] {
        let denied = config(profile);
        assert_eq!(
            denied.validate(),
            Err(ContractError::InvalidField("profile_id"))
        );
        let failure = config_from_proto(&config_to_proto(&denied)).unwrap_err();
        assert_eq!(failure.code(), tonic::Code::InvalidArgument);
    }
}

#[test]
fn mtp_missing_or_future_selection_cannot_fall_back_to_native() {
    // A future unknown length-delimited oneof tag 5 is discarded by prost;
    // the resulting absent selection must still be refused by the contract.
    let unknown = proto::InferenceMode::decode(b"\x2a\x00".as_slice()).unwrap();
    assert!(unknown.selection.is_none());
    for absent in [
        None,
        Some(proto::InferenceMode { selection: None }),
        Some(unknown),
    ] {
        let mut wire = config_to_proto(&config(NATIVE_MTP));
        wire.mode = absent;
        let failure = config_from_proto(&wire).unwrap_err();
        assert_eq!(failure.code(), tonic::Code::InvalidArgument);
        assert_eq!(failure.message(), "missing_inference_mode");
    }
}

fn assert_substituted_modes_refused(
    matching: &LoadedModel,
    requested: &RuntimeConfig,
    opposite: &str,
) {
    for substituted in [
        InferenceMode::Native,
        InferenceMode::ExperimentalKarPle {
            profile_id: "qwen-iq3-s-l2-v4-ple".into(),
        },
        mode(opposite),
    ] {
        let mut different = matching.clone();
        different.effective_mode = substituted;
        assert_eq!(
            different.validate_for_load(&descriptor(), requested),
            Err(ContractError::InvalidField("loaded_inference_mode"))
        );
    }
}

#[test]
fn mtp_loaded_effective_profile_cannot_be_substituted_or_silently_disabled() {
    for requested_profile in [NATIVE_MTP, KAR_MTP] {
        let requested = config(requested_profile);
        let matching = LoadedModel {
            handle: "typed-contract-only".into(),
            descriptor: descriptor(),
            load_config_version: 1,
            effective_mode: requested.inference_mode.clone(),
            mode_identity_digest:
                "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".into(),
        };
        assert_eq!(
            matching.validate_for_load(&descriptor(), &requested),
            Ok(())
        );
        assert_eq!(
            loaded_to_proto(&matching).effective_mode,
            Some(mode_to_proto(&requested.inference_mode))
        );
        let opposite = if requested_profile == NATIVE_MTP {
            KAR_MTP
        } else {
            NATIVE_MTP
        };
        assert_substituted_modes_refused(&matching, &requested, opposite);
    }
}

#[test]
fn mtp_profile_permission_and_budget_remain_in_canonical_load_payload() {
    // The operation UUID is omitted exactly as in the existing replay digest
    // source. Distinct bytes are proved here, not runtime replay behavior.
    let original = proto::LoadRequest {
        operation_id: String::new(),
        expected_epoch: "01234567-89ab-4cde-8123-456789abcdef".into(),
        model: Some(descriptor_to_proto(&descriptor())),
        config: Some(config_to_proto(&config(NATIVE_MTP))),
    };
    let expected = original.encode_to_vec();
    let mut other_profile = original.clone();
    other_profile.config = Some(config_to_proto(&config(KAR_MTP)));
    let mut other_permission = original.clone();
    other_permission.config.as_mut().unwrap().allow_experimental = false;
    let mut other_budget = original.clone();
    other_budget.config.as_mut().unwrap().gpu_memory_limit_bytes = Some(134_217_728);
    for changed in [other_profile, other_permission, other_budget] {
        let bytes = changed.encode_to_vec();
        assert_ne!(bytes, expected);
        assert_eq!(
            proto::LoadRequest::decode(bytes.as_slice()).unwrap(),
            changed
        );
    }
}
