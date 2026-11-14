//! Identity digests of the mode a load publishes (mode, execution policy, KAR expert source).
use super::{
    ADAPTIVE_SLOTS_EXECUTION, BackendError, Digest, INTEGER_WINDOWED_EXECUTION, InferenceMode, KAR_PROFILE,
    MODE_DIGEST, ModelBinding, OPTIMIZED_EXECUTION, ORIGINAL_SERVE_EXECUTION, QUEUED_OWNERS_EXECUTION,
    RESIDENT_OWNERS_EXECUTION, RETAINED_SCRATCH_EXECUTION, STREAMED_SPILL_EXECUTION, Sha256, invalid, requires_kar,
};

/// `sha256:` followed by the lowercase hex of a finished digest: the form of every published identity.
fn hex_digest(digest: Sha256) -> String {
    use std::fmt::Write;
    let mut result = String::from("sha256:");
    for value in digest.finalize() {
        let _ = write!(result, "{value:02x}");
    }
    result
}

/// The identity record of an execution mode: SHA-256 over its fields, each followed by a newline.
fn lines_digest<'a>(fields: impl IntoIterator<Item = &'a str>) -> String {
    let mut digest = Sha256::new();
    for field in fields {
        digest.update(field.as_bytes());
        digest.update(b"\n");
    }
    hex_digest(digest)
}

pub(super) fn selected_bound_mode(
    binding: &ModelBinding,
    mode: &InferenceMode,
) -> Result<(InferenceMode, String), BackendError> {
    let (base, base_digest) = bound_mode(binding);
    match mode {
        InferenceMode::ExperimentalMtp { profile_id } => {
            if requires_kar(mode) != matches!(base, InferenceMode::ExperimentalKarPle { .. }) {
                return Err(invalid("MTP input provider mismatch"));
            }
            let pins = binding.mtp_pack_identity().map_err(|_| invalid("MTP pack identity absent"))?;
            Ok((mode.clone(), mtp_mode_digest(&base_digest, profile_id, pins)))
        }
        _ => Ok((base, base_digest)),
    }
}
pub(super) fn optimized_execution_digest(bound_digest: &str, ranked_profile: Option<&str>) -> String {
    lines_digest([
        "leleka-optimized-execution-v2",
        "bounded-resident-raw-expert-source-52gib-headroom8gib-v1",
        "complete-routed-gpu-finite-guard-v1",
        bound_digest,
        OPTIMIZED_EXECUTION,
        if ranked_profile.is_some() { "ranked-pinned-prefix-bounded-spill-v1" } else { "original-matrix-lru-index-v1" },
        ranked_profile.unwrap_or("none"),
    ])
}
// Fixed actor policy and profile identity; no caller-controlled mode field.
pub(super) fn queued_owners_execution_digest(bound_digest: &str, ranked_profile: &str) -> String {
    lines_digest([
        "leleka-optimized-queued-owners-execution-v1",
        "bounded-resident-raw-expert-source-52gib-headroom8gib-v1",
        "complete-routed-gpu-finite-guard-v1",
        bound_digest,
        QUEUED_OWNERS_EXECUTION,
        "ranked-pinned-prefix-bounded-spill-v1",
        ranked_profile,
        "compact-head-finite-greedy-v1",
        "gr-batch-inject-t1-t3-v1",
        "mtp-admitted-input-prefix-v1",
    ])
}
pub(super) fn adaptive_slots_execution_digest(bound_digest: &str, ranked_profile: &str) -> String {
    lines_digest([
        "leleka-strata-adaptive-slots-v6-original-group16-prompt",
        retained_scratch_execution_digest(bound_digest, ranked_profile).as_str(),
        ADAPTIVE_SLOTS_EXECUTION,
        "adapt4-max96-gain1.5-decay0.7-whole-raw-triplet-event-completed",
        "shared192-raw24g-reserve128m-three-allocations-all-host-bank",
        "prompt-all-used-nonresident-gpu-ascending-expert-id-single16-real-whole-triplets",
        "verification-private-first-occurrence-last-floor-nmiss-times141-div256-single16-owner-real-whole-triplets",
        "first-window-real-current-source-seed-reuse-coupled-target-draft-rollback",
        "adaptive-final-singleton-joint-chunk-fresh-tail-one-shortens-prior-tile-final-pair",
        "ephemeral-host16m-actual-preparation-owned-capacities-and-metadata",
        "whole-output-t1-to64-four-roles-256owners37273600-plus-working-reserve128m",
        "request-host512m-cpu48m-ephemeral16m-real-dynamic-prefix-and-journal-charge",
        "native-cpu-original-3cf03257-upto8-rows-concurrent-owned-jobs",
        "model-pool160m-source52g-real8g-headroom-request16jobs48m-outer64-native-qsa-ledger",
        "gdn-journal18350596-all36-accepted-prefix-replay-t3-host512m",
        "original-moe-prompt-gu1280-group16-down2560-actual-maxr-tile-streamk-bounds-d4-down20-42",
        "original-mmq-group-bank-explicit-admitted-model-prompt-capacity1-to8192",
        "native-qsa-page4-int8-clock-original-decode-fastmath-norm256-rope-text",
        "original-fused-gdn-t1-native-bf16-conv-ab-stepnorm-precise",
        "incremental-capacity52g-pretouch-future-plus8g-full-sha-index-before-publication",
    ])
}
pub(super) fn resident_owners_execution_digest(bound_digest: &str, ranked_profile: &str) -> String {
    lines_digest([
        "leleka-resident-owners-v2-original-prompt",
        retained_scratch_execution_digest(bound_digest, ranked_profile).as_str(),
        RESIDENT_OWNERS_EXECUTION,
        "shared192-main-lru24g-preload-floor1g-reserve128m-metadata16m",
        "gdn-journal18350596-all36-accepted-prefix-replay-t3-host512m",
        "original-moe-prompt-gu1280-group16-down2560-actual-maxr-tile-streamk-bounds-d4-down20-42",
        "original-mmq-group-bank-explicit-admitted-model-prompt-capacity1-to8192",
        "native-qsa-page4-int8-clock-original-decode-fastmath-norm256-rope-text",
        "original-fused-gdn-t1-native-bf16-conv-ab-stepnorm-precise",
        "incremental-capacity52g-pretouch-future-plus8g-full-sha-index-before-publication",
    ])
}
pub(super) fn retained_scratch_execution_digest(bound_digest: &str, ranked_profile: &str) -> String {
    lines_digest([
        "leleka-retained-gdn-qk-qsa-scratch-v1",
        streamed_spill_execution_digest(bound_digest, ranked_profile).as_str(),
        RETAINED_SCRATCH_EXECUTION,
        "whole-qk40960-tail6144-positive-zero-fullfinite-v1",
        "qsa-five-actual-owners108544-three-fullfinite-v1",
        "eager149504-before-profile-128mib-guard-v1",
    ])
}
pub(super) fn streamed_spill_execution_digest(bound_digest: &str, ranked_profile: &str) -> String {
    lines_digest([
        "leleka-streamed-spill-queued-owners-execution-v1",
        bound_digest,
        STREAMED_SPILL_EXECUTION,
        "same-fd-full-sha-opaque-capture-adopt-v1",
        "bounded-resident-raw-expert-source-52gib-headroom8gib-v1",
        "complete-routed-gpu-finite-guard-v1",
        "ranked-prefix-spill-floor-1073741824-v1",
        ranked_profile,
        "compact-head-finite-greedy-v1",
        "gr-batch-inject-t1-t3-v1",
        "mtp-admitted-input-prefix-v1",
    ])
}
pub(super) fn original_serve_execution_digest(bound_digest: &str) -> String {
    lines_digest([
        "leleka-original-serve-execution-v1",
        bound_digest,
        ORIGINAL_SERVE_EXECUTION,
        "original-generate-cpp-mode17-spec4-suffix3-verify-t6-mtp-t4",
        "original-batched-prefill-fused-gr-high-only-bf16-mixed-force-batched",
        "native-verifier-window-gdn-journal-qsa-journal-accepted-prefix-commit",
        "routed-experts-all-cpu-tier-empty-gpu-plan",
        "request-reset-to-empty-prompt-no-conversation-cache",
    ])
}
pub(super) fn kar_expert_mode_digest(bound_digest: &str, identity: &[u8; 32]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"leleka-kar-expert-mode-v1\n");
    digest.update(bound_digest.as_bytes());
    digest.update(b"\n");
    digest.update(identity);
    hex_digest(digest)
}
pub(super) fn execution_mode_digest(bound_digest: &str) -> String {
    lines_digest(["leleka-execution-v1", bound_digest, INTEGER_WINDOWED_EXECUTION])
}
pub(super) fn mtp_mode_digest(base: &str, profile: &str, pins: [&str; 3]) -> String {
    lines_digest(
        ["leleka-mtp-v1", base, profile, "depth=4", "attention=fp16-dense", "experts=s2-greedy"]
            .into_iter()
            .chain(pins),
    )
}

// The mode identity binds actual verified archive/profile bytes and the native
// FP16-QSA/no-MTP implementation, independently of the requested mode label.
pub(super) fn bound_mode(binding: &ModelBinding) -> (InferenceMode, String) {
    match binding.kar_ple_binding() {
        None => (InferenceMode::Native, MODE_DIGEST.into()),
        Some(provider) => (
            InferenceMode::ExperimentalKarPle { profile_id: KAR_PROFILE.into() },
            kar_mode_digest(provider.archive_digest(), provider.profile_digest()),
        ),
    }
}
pub(super) fn kar_mode_digest(archive: &[u8; 32], profile: &[u8; 32]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"leleka-kar-ple-v1\n");
    digest.update(MODE_DIGEST.as_bytes());
    digest.update(b"\n");
    digest.update(KAR_PROFILE.as_bytes());
    digest.update(b"\n");
    digest.update(archive);
    digest.update(profile);
    hex_digest(digest)
}
