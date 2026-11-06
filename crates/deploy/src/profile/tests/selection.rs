//! Picking a profile from the detected GPU or an explicit name.

#[allow(unused_imports)]
use super::*;

#[test]
fn auto_selection_picks_the_server_and_the_laptop_profile() {
    let server = resolve(None, Some(&gpu("NVIDIA GeForce RTX 5090", 120, 32607))).unwrap();
    assert_eq!(server.name, "rtx5090-32g");
    assert_eq!(server.kar_source, KarSource::Memfd);
    let laptop = resolve(
        Some("auto"),
        Some(&gpu("NVIDIA GeForce RTX 3080 Laptop GPU", 86, 16384)),
    )
    .unwrap();
    assert_eq!(laptop.name, "rtx3080-16g");
    assert_eq!(laptop.kar_source, KarSource::File);
    assert_eq!(
        laptop.context_tokens, 262144,
        "the owner's real work is 256k"
    );
    assert_eq!(
        (laptop.prefill_capacity, laptop.memory.prefix_cache_block),
        (Some(6144), Some(6144))
    );
    assert_eq!(laptop.memory.prefix_cache_tail.as_deref(), Some("prompt"));
}

#[test]
fn unmatched_gpu_and_missing_gpu_give_actionable_errors() {
    let error = resolve(None, Some(&gpu("NVIDIA GeForce RTX 4090", 89, 24564))).unwrap_err();
    assert!(error.contains("--profile FILE"), "{error}");
    assert!(resolve(None, None).unwrap_err().contains("--profile"));
    assert!(
        resolve(Some("nope"), None)
            .unwrap_err()
            .contains("rtx5090-32g")
    );
}

#[test]
fn explicit_name_overrides_the_detected_gpu() {
    let forced = resolve(
        Some("rtx3080-16g"),
        Some(&gpu("NVIDIA GeForce RTX 5090", 120, 32607)),
    )
    .unwrap();
    assert_eq!(forced.name, "rtx3080-16g");
}
