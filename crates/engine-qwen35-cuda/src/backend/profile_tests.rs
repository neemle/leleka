//! The ranked expert profile read through the WeightSource port: the refusals and their order are the ones of the
//! former file read, and the double of the port stands in for the file.
use super::sources::{read_pinned_profile, read_ranked_expert_profile};
use super::{
    BackendError, Digest, ErrorCode, RANKED_EXPERT_PROFILE_BYTES, RANKED_EXPERT_PROFILE_SHA, RankedExpertProfileSource,
    Sha256,
};
use leleka_model_format::weight_source::MemWeightSource;

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn refusal(error: BackendError) -> String {
    assert_eq!(error.code, ErrorCode::InvalidRequest);
    error.message
}

fn patterned() -> Vec<u8> {
    (0..RANKED_EXPERT_PROFILE_BYTES).map(|i| (i % 251) as u8).collect()
}

#[test]
fn a_profile_of_the_pinned_length_and_digest_is_read_whole() {
    let bytes = patterned();
    let source = MemWeightSource::from_vec(bytes.clone());
    assert_eq!(read_pinned_profile(&source, &hex(&bytes)), Ok(bytes));
}

#[test]
fn a_profile_of_another_length_is_an_extent_mismatch_before_any_read() {
    let mut bytes = patterned();
    bytes.pop();
    let source = MemWeightSource::from_vec(bytes.clone());
    let error = read_pinned_profile(&source, &hex(&bytes)).unwrap_err();
    assert_eq!(refusal(error), "ranked expert profile extent mismatch");
}

#[test]
fn a_profile_with_one_changed_byte_is_a_digest_mismatch() {
    let bytes = patterned();
    let mut changed = bytes.clone();
    changed[1000] ^= 1;
    let source = MemWeightSource::from_vec(changed);
    let error = read_pinned_profile(&source, &hex(&bytes)).unwrap_err();
    assert_eq!(refusal(error), "ranked expert profile digest mismatch");
}

fn temp_profile(tag: &str, bytes: &[u8]) -> RankedExpertProfileSource {
    let path = std::env::temp_dir().join(format!("ranked-profile-{tag}-{}", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    RankedExpertProfileSource { path, sha256: RANKED_EXPERT_PROFILE_SHA.to_string() }
}

#[test]
fn the_file_adapter_refuses_in_the_order_of_the_former_read() {
    let unknown = RankedExpertProfileSource { path: "missing".into(), sha256: "00".repeat(32) };
    let message = refusal(read_ranked_expert_profile(&unknown).unwrap_err());
    assert_eq!(message, "unrecognized ranked expert profile");
    let missing = RankedExpertProfileSource {
        path: std::env::temp_dir().join("ranked-profile-absent-file"),
        sha256: RANKED_EXPERT_PROFILE_SHA.to_string(),
    };
    let message = refusal(read_ranked_expert_profile(&missing).unwrap_err());
    assert_eq!(message, "ranked expert profile unavailable");
    let short = temp_profile("short", &patterned()[1..]);
    let message = refusal(read_ranked_expert_profile(&short).unwrap_err());
    assert_eq!(message, "ranked expert profile extent mismatch");
    let wrong = temp_profile("wrong", &patterned());
    let message = refusal(read_ranked_expert_profile(&wrong).unwrap_err());
    assert_eq!(message, "ranked expert profile digest mismatch");
    for source in [short, wrong] {
        std::fs::remove_file(source.path).unwrap();
    }
}
