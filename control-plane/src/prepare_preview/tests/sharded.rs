//! Manifest-pinned sharded previews and the partitioned archive round trip.

use super::super::*;
use super::fixtures::{one_shard, one_shard_with_arch};
use crate::model::ModelFile;

#[cfg(unix)] // archive preparation is an offline Unix tool
#[tokio::test]
async fn prepares_and_verifies_manifest_pinned_sharded_preview() {
    let directory =
        std::env::temp_dir().join(format!("strata-preview-shards-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir(&directory).unwrap();
    let mut dense = Vec::new();
    for index in 0..32 {
        dense.extend_from_slice(&[-1.0f32, -0.25, 0.25, 1.0][index % 4].to_le_bytes());
    }
    let f32 = one_shard("dense", 0, 32, &dense);
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for (index, byte) in block[2..66].iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(3);
    }
    block[74] = 0x55;
    let iq3 = one_shard_with_arch("expert", 21, 256, &block, false);
    fs::write(directory.join("a-f32.gguf"), &f32).unwrap();
    fs::write(directory.join("z-iq3.gguf"), &iq3).unwrap();
    let mut manifest = Manifest {
        schema_version: 1,
        files: vec![
            ModelFile {
                name: "z-iq3.gguf".into(),
                url: "https://example.invalid/z".into(),
                size: iq3.len() as u64,
                sha256: hex::encode(Sha256::digest(&iq3)),
            },
            ModelFile {
                name: "a-f32.gguf".into(),
                url: "https://example.invalid/a".into(),
                size: f32.len() as u64,
                sha256: hex::encode(Sha256::digest(&f32)),
            },
        ],
    };
    let output = directory.join("sharded.kar");
    let identity = derived_mixed::fingerprint_shards(&manifest, &directory).unwrap();
    let result = prepare_sharded(&manifest, &directory, &output, 2).unwrap();
    assert_eq!(result.archive.tensor_count, 2);
    assert_eq!(result.archive.source_digest, identity.derived_sha256);
    assert_eq!(result.archive.source_bytes, identity.derived_bytes);
    assert_eq!(
        verify_sharded(&manifest, &directory, &output).unwrap(),
        result.archive
    );
    assert!(matches!(
        crate::model_pipeline::ensure_sharded_preview(&manifest, &directory, &output, 2)
            .await
            .unwrap(),
        crate::model_pipeline::PreviewOutcome::Reused(_)
    ));
    assert!(
        crate::model_pipeline::ensure_sharded_preview(&manifest, &directory, &output, 3)
            .await
            .is_err()
    );
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(result.provenance_path.unwrap()).unwrap()).unwrap();
    assert_eq!(
        record["schema"],
        "strata-next/sharded-preview-provenance-v1"
    );
    assert_eq!(record["shards"][0]["name"], "a-f32.gguf");
    assert_eq!(record["tensors"][1]["derived_offset"], 128);
    let streamed_output = directory.join("streamed.kar");
    let streamed = prepare_sharded_streamed(&manifest, &directory, &streamed_output, 2).unwrap();
    assert_eq!(streamed.archive.source_digest, identity.derived_sha256);
    assert_eq!(streamed.archive.tensor_count, 2);
    let decoded = kar::decode_preview_tensor(&streamed_output, "dense", 2).unwrap();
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
    assert_eq!(
        verify_sharded_streamed(&manifest, &directory, &streamed_output, 2).unwrap(),
        streamed.archive
    );
    let sampled = crate::kar_quality::analyze(&manifest, &directory, &streamed_output, 2).unwrap();
    assert_eq!(
        sampled.records.len(),
        streamed.archive.tensor_count as usize
    );
    assert!(
        sampled
            .records
            .iter()
            .all(|record| { record.sampled_elements > 0 && record.relative_l2.is_finite() })
    );
    let reused =
        crate::kar_quality::analyze_previously_verified(&manifest, &directory, &streamed_output, 2)
            .unwrap();
    assert!(
        reused
            .records
            .iter()
            .zip(&sampled.records)
            .all(|(a, b)| { a.name == b.name && a.relative_l2 == b.relative_l2 })
    );
    assert!(verify_sharded_streamed(&manifest, &directory, &streamed_output, 3).is_err());
    assert!(verify_sharded(&manifest, &directory, &streamed_output).is_err());
    let streamed_record: serde_json::Value =
        serde_json::from_slice(&fs::read(streamed.provenance_path.unwrap()).unwrap()).unwrap();
    assert_eq!(
        streamed_record["schema"],
        "strata-next/sharded-stream-provenance-v4"
    );
    assert_eq!(
        streamed_record["partitioned_tensors"],
        serde_json::json!([])
    );
    assert_eq!(streamed_record["levels"], 2);
    assert!(prepare_sharded_streamed(&manifest, &directory, &streamed_output, 2).is_err());
    manifest.files[0].sha256 = "00".repeat(32);
    assert!(verify_sharded(&manifest, &directory, &output).is_err());
    assert!(verify_sharded_streamed(&manifest, &directory, &streamed_output, 2).is_err());
    manifest.files[0].sha256 = hex::encode(Sha256::digest(&iq3));
    let mut corrupted = fs::read(&output).unwrap();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 1;
    fs::write(&output, corrupted).unwrap();
    assert!(
        crate::model_pipeline::ensure_sharded_preview(&manifest, &directory, &output, 2)
            .await
            .is_err()
    );
    fs::remove_dir_all(directory).unwrap();
}

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn streamed_sharded_archive_roundtrips_partitioned_tensor_records() {
    let directory =
        std::env::temp_dir().join(format!("strata-stream-split-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir(&directory).unwrap();
    let dense = (0..512)
        .flat_map(|index| [-1.0f32, -0.25, 0.25, 1.0][index % 4].to_le_bytes())
        .collect::<Vec<_>>();
    let dense_shard = one_shard("dense", 0, 512, &dense);
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let iq3_shard = one_shard_with_arch("expert", 21, 256, &block, false);
    let files = [("a-dense.gguf", dense_shard), ("z-iq3.gguf", iq3_shard)]
        .into_iter()
        .map(|(name, bytes)| {
            fs::write(directory.join(name), &bytes).unwrap();
            ModelFile {
                name: name.into(),
                url: "https://example.invalid/source".into(),
                size: bytes.len() as u64,
                sha256: hex::encode(Sha256::digest(&bytes)),
            }
        })
        .collect();
    let manifest = Manifest {
        schema_version: 1,
        files,
    };
    let archive = directory.join("split.kar");
    let result =
        prepare_sharded_streamed_with_limit(&manifest, &directory, &archive, 2, 256).unwrap();
    assert_eq!(result.archive.tensor_count, 3);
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
    assert_eq!(
        verify_sharded_inner(&manifest, &directory, &archive, Some(2), 256, None).unwrap(),
        result.archive
    );
    assert!(verify_sharded_streamed(&manifest, &directory, &archive, 2).is_err());
    let provenance: serde_json::Value =
        serde_json::from_slice(&fs::read(result.provenance_path.unwrap()).unwrap()).unwrap();
    let parts = provenance["partitioned_tensors"][0]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["dimensions"], serde_json::json!([256]));
    assert_eq!(parts[1]["derived_offset"], 1024);
    for (number, part) in parts.iter().enumerate() {
        let name = part["name"].as_str().unwrap();
        let decoded = kar::decode_preview_tensor(&archive, name, 2).unwrap();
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
    fs::remove_dir_all(directory).unwrap();
}
