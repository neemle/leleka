//! Streamed preparation of unsplittable tensors and the selected overlay.

use super::super::*;
use super::fixtures::{one_shard, one_shard_with_arch, scratch_dir, write_manifest};

/// An IQ3_S shard and a kind-20 shard that cannot be split or calibrated.
fn unsplittable_shards(directory: &Path) -> Manifest {
    let first = one_shard_with_arch("a", 21, 256, &[0u8; iq3_s::BLOCK_BYTES], true);
    let second = one_shard_with_arch("b", 20, 32, &[0u8; 18], false);
    write_manifest(directory, vec![("a.gguf", first), ("b.gguf", second)])
}

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn streamed_preparation_keeps_unsplittable_tensors_exact() {
    let directory = scratch_dir("strata-stream-raw");
    let manifest = unsplittable_shards(&directory);
    let archive = directory.join("raw.kar");
    let result = prepare_sharded_streamed(&manifest, &directory, &archive, 2).unwrap();
    assert_eq!(result.archive.max_planes, 0);
    assert_eq!(result.maximum_relative_l2, 0.0);
    let sampled = crate::kar_quality::analyze(&manifest, &directory, &archive, 2).unwrap();
    assert_eq!(sampled.records.len(), 2);
    assert!(
        sampled
            .records
            .iter()
            .all(|record| record.relative_l2 == 0.0)
    );
    let reused =
        crate::kar_quality::analyze_previously_verified(&manifest, &directory, &archive, 2)
            .unwrap();
    assert!(
        reused
            .records
            .iter()
            .all(|record| record.relative_l2 == 0.0)
    );
    let verified = verify_sharded_streamed(&manifest, &directory, &archive, 2).unwrap();
    assert_eq!(verified, result.archive);
    fs::remove_dir_all(directory).unwrap();
}

/// A dense shard of 256 ramp values and an IQ3_S shard; returns the values.
fn overlay_shards(directory: &Path) -> (Manifest, Vec<f32>) {
    let values = (0..256)
        .map(|index| (index as f32 - 127.5) / 128.0)
        .collect::<Vec<_>>();
    let dense = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let extra = one_shard_with_arch("extra", 21, 256, &[0u8; iq3_s::BLOCK_BYTES], false);
    let shards = vec![
        ("a.gguf", one_shard("dense", 0, 256, &dense)),
        ("b.gguf", extra),
    ];
    (write_manifest(directory, shards), values)
}

fn write_overlay_policy(directory: &Path, archive_digest: [u8; 32]) -> PathBuf {
    let policy = directory.join("candidates.json");
    fs::write(
        &policy,
        serde_json::to_vec(&serde_json::json!({
            "schema": "strata-next/proposed-kar-precision-candidates-v1",
            "source_archive_sha256": hex::encode(archive_digest),
            "proposed_levels": 3,
            "records": [{"name": "dense", "elements": 256}],
        }))
        .unwrap(),
    )
    .unwrap();
    policy
}

fn assert_overlay_reconstructs(overlay: &Path, values: &[f32], maximum_relative_l2: f64) {
    let decoded = kar::decode_preview_tensor(overlay, "dense", 3).unwrap();
    let error_sum = decoded
        .iter()
        .zip(values)
        .map(|(actual, expected)| f64::from(actual - expected).powi(2))
        .sum::<f64>();
    let reference_sum = values
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>();
    assert!(((error_sum / reference_sum).sqrt() - maximum_relative_l2).abs() < 1e-7);
}

fn assert_overlay_selection(base: &Path, overlay: &Path) {
    let selection = crate::kar_overlay::resolve_verified(base, overlay).unwrap();
    assert_eq!(selection.replacement_count, 1);
    assert_eq!(selection.records.len(), 2);
    assert_eq!(selection.records[0].name, "dense");
    assert_eq!(selection.records[0].archive, "overlay");
    assert_eq!(selection.records[1].archive, "base");
}

fn corrupt_overlay_provenance(provenance_path: &Path) {
    let mut provenance: serde_json::Value =
        serde_json::from_slice(&fs::read(provenance_path).unwrap()).unwrap();
    provenance["records"][0]["f32_sha256"] = serde_json::json!("00".repeat(32));
    fs::write(provenance_path, serde_json::to_vec(&provenance).unwrap()).unwrap();
}

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn selected_overlay_reconstructs_source_and_cleans_staging() {
    let directory = scratch_dir("strata-overlay");
    let (manifest, values) = overlay_shards(&directory);
    let base = directory.join("base.kar");
    let prepared = prepare_sharded_streamed(&manifest, &directory, &base, 2).unwrap();
    let policy = write_overlay_policy(&directory, prepared.archive_digest);
    let overlay = directory.join("overlay.kar");
    let result =
        crate::kar_overlay::prepare(&manifest, &directory, &base, &policy, &overlay).unwrap();
    assert_eq!(result.record_count, 1);
    assert_eq!(kar::verify(&overlay).unwrap().max_planes, 3);
    assert!(result.maximum_relative_l2.is_finite());
    assert_overlay_reconstructs(&overlay, &values, result.maximum_relative_l2);
    assert!(result.provenance_path.exists());
    let comparison = crate::kar_overlay::compare(&manifest, &directory, &base, &overlay).unwrap();
    assert_eq!(comparison.records.len(), 1);
    assert_eq!(comparison.records[0].name, "dense");
    assert_overlay_selection(&base, &overlay);
    corrupt_overlay_provenance(&result.provenance_path);
    assert!(crate::kar_overlay::resolve_verified(&base, &overlay).is_err());
    assert!((comparison.records[0].overlay_relative_l2 - result.maximum_relative_l2).abs() < 1e-7);
    let staging = format!("overlay.kar.overlay-sections-{}", std::process::id());
    assert!(!directory.join(staging).exists());
    fs::remove_dir_all(directory).unwrap();
}
