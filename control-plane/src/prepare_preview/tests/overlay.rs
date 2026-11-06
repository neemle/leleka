//! Streamed preparation of unsplittable tensors and the selected overlay.

use super::super::*;
use super::fixtures::{one_shard, one_shard_with_arch};
use crate::model::ModelFile;

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn streamed_preparation_keeps_unsplittable_tensors_exact() {
    let directory = std::env::temp_dir().join(format!("strata-stream-raw-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir(&directory).unwrap();
    let mut files = Vec::new();
    for (name, kind, elements, payload) in [
        ("a", 21, 256, vec![0u8; iq3_s::BLOCK_BYTES]),
        ("b", 20, 32, vec![0u8; 18]),
    ] {
        let bytes = one_shard_with_arch(name, kind, elements, &payload, name == "a");
        let filename = format!("{name}.gguf");
        fs::write(directory.join(&filename), &bytes).unwrap();
        files.push(ModelFile {
            name: filename,
            url: "https://example.invalid/source".into(),
            size: bytes.len() as u64,
            sha256: hex::encode(Sha256::digest(&bytes)),
        });
    }
    let manifest = Manifest {
        schema_version: 1,
        files,
    };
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
    assert_eq!(
        verify_sharded_streamed(&manifest, &directory, &archive, 2).unwrap(),
        result.archive
    );
    fs::remove_dir_all(directory).unwrap();
}

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn selected_overlay_reconstructs_source_and_cleans_staging() {
    let directory = std::env::temp_dir().join(format!("strata-overlay-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir(&directory).unwrap();
    let values = (0..256)
        .map(|index| (index as f32 - 127.5) / 128.0)
        .collect::<Vec<_>>();
    let dense = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let files = [
        ("a.gguf", one_shard("dense", 0, 256, &dense)),
        (
            "b.gguf",
            one_shard_with_arch("extra", 21, 256, &[0u8; iq3_s::BLOCK_BYTES], false),
        ),
    ]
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
    let base = directory.join("base.kar");
    let prepared = prepare_sharded_streamed(&manifest, &directory, &base, 2).unwrap();
    let policy = directory.join("candidates.json");
    fs::write(
        &policy,
        serde_json::to_vec(&serde_json::json!({
            "schema": "strata-next/proposed-kar-precision-candidates-v1",
            "source_archive_sha256": hex::encode(prepared.archive_digest),
            "proposed_levels": 3,
            "records": [{"name": "dense", "elements": 256}],
        }))
        .unwrap(),
    )
    .unwrap();
    let overlay = directory.join("overlay.kar");
    let result =
        crate::kar_overlay::prepare(&manifest, &directory, &base, &policy, &overlay).unwrap();
    assert_eq!(result.record_count, 1);
    assert_eq!(kar::verify(&overlay).unwrap().max_planes, 3);
    assert!(result.maximum_relative_l2.is_finite());
    let decoded = kar::decode_preview_tensor(&overlay, "dense", 3).unwrap();
    let error_sum = decoded
        .iter()
        .zip(&values)
        .map(|(actual, expected)| f64::from(actual - expected).powi(2))
        .sum::<f64>();
    let reference_sum = values
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>();
    assert!(((error_sum / reference_sum).sqrt() - result.maximum_relative_l2).abs() < 1e-7);
    assert!(result.provenance_path.exists());
    let comparison = crate::kar_overlay::compare(&manifest, &directory, &base, &overlay).unwrap();
    assert_eq!(comparison.records.len(), 1);
    assert_eq!(comparison.records[0].name, "dense");
    let selection = crate::kar_overlay::resolve_verified(&base, &overlay).unwrap();
    assert_eq!(selection.replacement_count, 1);
    assert_eq!(selection.records.len(), 2);
    assert_eq!(selection.records[0].name, "dense");
    assert_eq!(selection.records[0].archive, "overlay");
    assert_eq!(selection.records[1].archive, "base");
    let mut provenance: serde_json::Value =
        serde_json::from_slice(&fs::read(&result.provenance_path).unwrap()).unwrap();
    provenance["records"][0]["f32_sha256"] = serde_json::json!("00".repeat(32));
    fs::write(
        &result.provenance_path,
        serde_json::to_vec(&provenance).unwrap(),
    )
    .unwrap();
    assert!(crate::kar_overlay::resolve_verified(&base, &overlay).is_err());
    assert!((comparison.records[0].overlay_relative_l2 - result.maximum_relative_l2).abs() < 1e-7);
    assert!(
        !directory
            .join(format!(
                "overlay.kar.overlay-sections-{}",
                std::process::id()
            ))
            .exists()
    );
    fs::remove_dir_all(directory).unwrap();
}
