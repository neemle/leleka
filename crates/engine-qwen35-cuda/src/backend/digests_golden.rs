//! Golden values of every identity digest on fixed inputs, taken from the code as it was before the digest functions
//! were unified (STRA-338 S5a). A change here is a change of the `mode_identity_digest` a running service publishes.
use super::{
    KAR_MTP_PROFILE, RANKED_EXPERT_PROFILE_SHA, adaptive_slots_execution_digest, execution_mode_digest,
    kar_expert_mode_digest, kar_mode_digest, mtp_mode_digest, optimized_execution_digest,
    original_serve_execution_digest, queued_owners_execution_digest, resident_owners_execution_digest,
    retained_scratch_execution_digest, streamed_spill_execution_digest,
};

const BOUND: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn golden_profile_digests() -> [(&'static str, String, &'static str); 4] {
    let profile = RANKED_EXPERT_PROFILE_SHA;
    [
        (
            "optimized without profile",
            optimized_execution_digest(BOUND, None),
            "sha256:4dc24ef3e7d280d4e5483fbb50d18fb9254e97e999ce7dfb2bd2be508db6a984",
        ),
        (
            "optimized with profile",
            optimized_execution_digest(BOUND, Some(profile)),
            "sha256:a8817a67f8f68bb0684a6651836cadc2cc36b5c8dd4828553996f709b8e8a04b",
        ),
        (
            "queued owners",
            queued_owners_execution_digest(BOUND, profile),
            "sha256:cc7d334b4eb726e8bac24ab5de32f3b3a9a23649a7f759014b72b8246aba6aba",
        ),
        (
            "streamed spill",
            streamed_spill_execution_digest(BOUND, profile),
            "sha256:713bf52214d58605db81c971266dae25b9e66495d52db1c76996665975d5c473",
        ),
    ]
}

fn golden_residency_digests() -> [(&'static str, String, &'static str); 4] {
    let profile = RANKED_EXPERT_PROFILE_SHA;
    [
        (
            "retained scratch",
            retained_scratch_execution_digest(BOUND, profile),
            "sha256:780249b732c71d4b95290fa10d26dd25a1d53761547cc6987ed86c32ce1a776a",
        ),
        (
            "resident owners",
            resident_owners_execution_digest(BOUND, profile),
            "sha256:c629d7629a0a3a3a9f57362eac601ef75598573da63b6afd2c0054d0cacca4da",
        ),
        (
            "adaptive slots",
            adaptive_slots_execution_digest(BOUND, profile),
            "sha256:b0668706ffe2095b700982849598f5980df78c039d367ab7dd9c54a085eab624",
        ),
        (
            "original serve",
            original_serve_execution_digest(BOUND),
            "sha256:5e712fad69be8561f847a294460b2583dd2ae37b81d4c818c4862f154d5ff130",
        ),
    ]
}

fn golden_mode_digests() -> [(&'static str, String, &'static str); 4] {
    [
        (
            "kar expert mode",
            kar_expert_mode_digest(BOUND, &[7u8; 32]),
            "sha256:d23577e8eb2da7fdf18cf57ef71e05b5c22601cd0fff65c21134a75d06143453",
        ),
        (
            "execution mode",
            execution_mode_digest(BOUND),
            "sha256:929698db8cb37f5513b1f6e5e080baac7cd5301f820f2385331cbf699b64546c",
        ),
        (
            "mtp mode",
            mtp_mode_digest(BOUND, KAR_MTP_PROFILE, ["pin-a", "pin-b", "pin-c"]),
            "sha256:cfd01b767d66a015d9e29f77bee84d606ea759a13e06d50b80129c14f474c98f",
        ),
        (
            "kar mode",
            kar_mode_digest(&[1u8; 32], &[2u8; 32]),
            "sha256:8481f48e452c12ca1c2351f2079d29c1ee2459ab45e86c06f67b2fe6217530a3",
        ),
    ]
}

#[test]
fn identity_digests_match_their_golden_values() {
    let golden = golden_profile_digests().into_iter().chain(golden_residency_digests()).chain(golden_mode_digests());
    for (name, got, want) in golden {
        assert_eq!(got, want, "{name} digest changed");
    }
}
