//! Manifest-pinned sharded previews and the partitioned archive round trip.

use super::super::*;
use super::fixtures::{
    iq3_pattern_block, one_shard, one_shard_with_arch, pinned_file, scratch_dir, write_manifest,
};

/// A dense F32 shard and an IQ3_S shard, pinned with the IQ3_S shard first.
fn mixed_shards(directory: &Path) -> (Manifest, Vec<u8>, Vec<u8>) {
    let mut dense = Vec::new();
    for index in 0..32 {
        dense.extend_from_slice(&[-1.0f32, -0.25, 0.25, 1.0][index % 4].to_le_bytes());
    }
    let f32 = one_shard("dense", 0, 32, &dense);
    let iq3 = one_shard_with_arch("expert", 21, 256, &iq3_pattern_block(), false);
    fs::write(directory.join("a-f32.gguf"), &f32).unwrap();
    fs::write(directory.join("z-iq3.gguf"), &iq3).unwrap();
    let manifest = Manifest {
        schema_version: 1,
        files: vec![
            pinned_file("z-iq3.gguf", "https://example.invalid/z", &iq3),
            pinned_file("a-f32.gguf", "https://example.invalid/a", &f32),
        ],
    };
    (manifest, dense, iq3)
}

async fn assert_pipeline_reuses(manifest: &Manifest, directory: &Path, output: &Path) {
    let reused = crate::model_pipeline::ensure_sharded_preview(manifest, directory, output, 2)
        .await
        .unwrap();
    assert!(matches!(
        reused,
        crate::model_pipeline::PreviewOutcome::Reused(_)
    ));
    let other_levels =
        crate::model_pipeline::ensure_sharded_preview(manifest, directory, output, 3);
    assert!(other_levels.await.is_err());
}

fn assert_sharded_record(provenance_path: PathBuf) {
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(provenance_path).unwrap()).unwrap();
    assert_eq!(
        record["schema"],
        "strata-next/sharded-preview-provenance-v1"
    );
    assert_eq!(record["shards"][0]["name"], "a-f32.gguf");
    assert_eq!(record["tensors"][1]["derived_offset"], 128);
}

fn assert_streamed_decodes(streamed_output: &Path, dense: &[u8]) {
    let decoded = kar::decode_preview_tensor(streamed_output, "dense", 2).unwrap();
    let reference = dense
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect::<Vec<_>>();
    assert_eq!(decoded.len(), reference.len());
    assert!(
        decoded
            .iter()
            .zip(&reference)
            .all(|(actual, expected)| (actual - expected).abs() < 0.1)
    );
}

fn assert_quality_samples(
    manifest: &Manifest,
    directory: &Path,
    streamed_output: &Path,
    tensor_count: usize,
) {
    let sampled = crate::kar_quality::analyze(manifest, directory, streamed_output, 2).unwrap();
    assert_eq!(sampled.records.len(), tensor_count);
    assert!(
        sampled
            .records
            .iter()
            .all(|record| { record.sampled_elements > 0 && record.relative_l2.is_finite() })
    );
    let reused =
        crate::kar_quality::analyze_previously_verified(manifest, directory, streamed_output, 2)
            .unwrap();
    assert!(
        reused
            .records
            .iter()
            .zip(&sampled.records)
            .all(|(a, b)| { a.name == b.name && a.relative_l2 == b.relative_l2 })
    );
}

fn assert_streamed_record(provenance_path: PathBuf) {
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(provenance_path).unwrap()).unwrap();
    assert_eq!(record["schema"], "strata-next/sharded-stream-provenance-v4");
    assert_eq!(record["partitioned_tensors"], serde_json::json!([]));
    assert_eq!(record["levels"], 2);
}

/// Prepares the streamed archive and checks its decode, quality and record.
fn assert_streamed_preview(
    manifest: &Manifest,
    directory: &Path,
    identity: &derived_mixed::ShardedIdentity,
    dense: &[u8],
) -> PathBuf {
    let output = directory.join("streamed.kar");
    let streamed = prepare_sharded_streamed(manifest, directory, &output, 2).unwrap();
    assert_eq!(streamed.archive.source_digest, identity.derived_sha256);
    assert_eq!(streamed.archive.tensor_count, 2);
    assert_streamed_decodes(&output, dense);
    let verified = verify_sharded_streamed(manifest, directory, &output, 2).unwrap();
    assert_eq!(verified, streamed.archive);
    let count = streamed.archive.tensor_count as usize;
    assert_quality_samples(manifest, directory, &output, count);
    assert!(verify_sharded_streamed(manifest, directory, &output, 3).is_err());
    assert!(verify_sharded(manifest, directory, &output).is_err());
    assert_streamed_record(streamed.provenance_path.unwrap());
    assert!(prepare_sharded_streamed(manifest, directory, &output, 2).is_err());
    output
}

async fn assert_tampering_is_rejected(
    manifest: &mut Manifest,
    directory: &Path,
    output: &Path,
    streamed_output: &Path,
    iq3: &[u8],
) {
    manifest.files[0].sha256 = "00".repeat(32);
    assert!(verify_sharded(manifest, directory, output).is_err());
    assert!(verify_sharded_streamed(manifest, directory, streamed_output, 2).is_err());
    manifest.files[0].sha256 = hex::encode(Sha256::digest(iq3));
    let mut corrupted = fs::read(output).unwrap();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 1;
    fs::write(output, corrupted).unwrap();
    let rejected = crate::model_pipeline::ensure_sharded_preview(manifest, directory, output, 2);
    assert!(rejected.await.is_err());
}

#[cfg(unix)] // archive preparation is an offline Unix tool
#[tokio::test]
async fn prepares_and_verifies_manifest_pinned_sharded_preview() {
    let directory = scratch_dir("strata-preview-shards");
    let (mut manifest, dense, iq3) = mixed_shards(&directory);
    let output = directory.join("sharded.kar");
    let identity = derived_mixed::fingerprint_shards(&manifest, &directory).unwrap();
    let result = prepare_sharded(&manifest, &directory, &output, 2).unwrap();
    assert_eq!(result.archive.tensor_count, 2);
    assert_eq!(result.archive.source_digest, identity.derived_sha256);
    assert_eq!(result.archive.source_bytes, identity.derived_bytes);
    let verified = verify_sharded(&manifest, &directory, &output).unwrap();
    assert_eq!(verified, result.archive);
    assert_pipeline_reuses(&manifest, &directory, &output).await;
    assert_sharded_record(result.provenance_path.unwrap());
    let streamed = assert_streamed_preview(&manifest, &directory, &identity, &dense);
    assert_tampering_is_rejected(&mut manifest, &directory, &output, &streamed, &iq3).await;
    fs::remove_dir_all(directory).unwrap();
}

/// A dense shard of 512 values and an IQ3_S shard, for the partitioning tests.
fn split_shards(directory: &Path) -> (Manifest, Vec<u8>) {
    let dense = (0..512)
        .flat_map(|index| [-1.0f32, -0.25, 0.25, 1.0][index % 4].to_le_bytes())
        .collect::<Vec<_>>();
    let dense_shard = one_shard("dense", 0, 512, &dense);
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let iq3_shard = one_shard_with_arch("expert", 21, 256, &block, false);
    let shards = vec![("a-dense.gguf", dense_shard), ("z-iq3.gguf", iq3_shard)];
    (write_manifest(directory, shards), dense)
}

fn assert_distortions_match(result: &PreviewSummary) {
    assert_eq!(result.tensor_distortions.len(), 3);
    assert_eq!(
        result.maximum_relative_l2,
        result
            .tensor_distortions
            .iter()
            .map(|entry| entry.relative_l2)
            .fold(0.0f64, f64::max)
    );
    assert!(
        result
            .tensor_distortions
            .iter()
            .all(|entry| entry.section_bytes > 0 && entry.relative_l2.is_finite())
    );
}

fn assert_partition_records(archive: &Path, dense: &[u8], provenance_path: PathBuf) {
    let provenance: serde_json::Value =
        serde_json::from_slice(&fs::read(provenance_path).unwrap()).unwrap();
    let parts = provenance["partitioned_tensors"][0]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["dimensions"], serde_json::json!([256]));
    assert_eq!(parts[1]["derived_offset"], 1024);
    for (number, part) in parts.iter().enumerate() {
        let name = part["name"].as_str().unwrap();
        let decoded = kar::decode_preview_tensor(archive, name, 2).unwrap();
        assert_eq!(decoded.len(), 256);
        for (actual, original) in decoded.iter().zip(
            dense[number * 1024..(number + 1) * 1024]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        ) {
            assert!((actual - original).abs() < 0.1);
        }
    }
}

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn streamed_sharded_archive_roundtrips_partitioned_tensor_records() {
    let directory = scratch_dir("strata-stream-split");
    let (manifest, dense) = split_shards(&directory);
    let archive = directory.join("split.kar");
    let result =
        prepare_sharded_streamed_with_limit(&manifest, &directory, &archive, 2, 256).unwrap();
    assert_eq!(result.archive.tensor_count, 3);
    assert_distortions_match(&result);
    let limits = PartLimits {
        max_part_elements: 256,
        ple_part_elements: None,
    };
    let verified = verify_sharded_inner(&manifest, &directory, &archive, Some(2), limits).unwrap();
    assert_eq!(verified, result.archive);
    assert!(verify_sharded_streamed(&manifest, &directory, &archive, 2).is_err());
    assert_partition_records(&archive, &dense, result.provenance_path.unwrap());
    fs::remove_dir_all(directory).unwrap();
}
