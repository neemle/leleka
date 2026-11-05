//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn kar_payload_preflight_rejects_too_small_volumes_conservatively() {
    assert_eq!(
        minimum_part_payload_bytes(707_775_598_080, 2).unwrap(),
        44_235_974_880
    );
    assert!(minimum_part_payload_bytes(707_775_598_080, 2).unwrap() > 23 * (1 << 30));
    assert_eq!(minimum_part_payload_bytes(4, 8).unwrap(), 4);
    assert!(minimum_part_payload_bytes(u64::MAX, 8).is_err());
}
use crate::model::ModelFile;

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn one_shard(name: &str, kind: u32, elements: u64, payload: &[u8]) -> Vec<u8> {
    one_shard_with_arch(name, kind, elements, payload, true)
}

fn one_shard_with_arch(
    name: &str,
    kind: u32,
    elements: u64,
    payload: &[u8],
    include_architecture: bool,
) -> Vec<u8> {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&u64::from(include_architecture).to_le_bytes());
    if include_architecture {
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
    }
    string(&mut gguf, name);
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&elements.to_le_bytes());
    gguf.extend_from_slice(&kind.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    gguf.extend_from_slice(payload);
    gguf
}

fn ple_shard(payload: &[u8]) -> Vec<u8> {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen35");
    string(&mut gguf, stream_parts::PLE_TENSOR_NAME);
    gguf.extend_from_slice(&2u32.to_le_bytes());
    gguf.extend_from_slice(&32u64.to_le_bytes());
    gguf.extend_from_slice(&16u64.to_le_bytes());
    gguf.extend_from_slice(&0u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    gguf.extend_from_slice(payload);
    gguf
}

#[test]
fn converts_two_small_f32_gguf_tensors_and_rejects_duplicate_output() {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&2u64.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen35");
    for (name, offset) in [("first", 0u64), ("second", 128)] {
        string(&mut gguf, name);
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&32u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&offset.to_le_bytes());
    }
    let data_start = gguf.len().div_ceil(32) * 32;
    gguf.resize(data_start, 0);
    for index in 0..64 {
        let value = [-1.0f32, -0.25, 0.25, 1.0][index % 4];
        gguf.extend_from_slice(&value.to_le_bytes());
    }
    let source_path =
        std::env::temp_dir().join(format!("strata-preview-{}.gguf", std::process::id()));
    let output =
        std::env::temp_dir().join(format!("strata-preview-{}.kar", std::process::id()));
    let _ = fs::remove_file(&output);
    fs::write(&source_path, &gguf).unwrap();
    let summary = prepare_f32(&source_path, &output, 2).unwrap();
    assert_eq!(summary.archive.tensor_count, 2);
    assert_eq!(summary.archive.total_elements, 64);
    assert!(summary.maximum_relative_l2.is_finite());
    assert_eq!(
        summary.archive.source_digest,
        hash_file(&source_path).unwrap()
    );
    assert_eq!(summary.archive_digest, hash_file(&output).unwrap());
    let staging = output.with_file_name(format!(
        "{}.parts-{}",
        output.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    assert!(!staging.exists());
    assert!(prepare_f32(&source_path, &output, 2).is_err());
    assert!(!staging.exists());
    let failed_source =
        std::env::temp_dir().join(format!("strata-preview-bad-{}.gguf", std::process::id()));
    let failed_output =
        std::env::temp_dir().join(format!("strata-preview-bad-{}.kar", std::process::id()));
    let _ = fs::remove_file(&failed_output);
    let mut broken = gguf.clone();
    let last = broken.len() - 4;
    broken[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&failed_source, broken).unwrap();
    assert!(
        prepare_f32(&failed_source, &failed_output, 2)
            .unwrap_err()
            .contains("invalid KAR normalization input")
    );
    assert!(!failed_output.exists());
    let failed_staging = failed_output.with_file_name(format!(
        "{}.parts-{}",
        failed_output.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    assert!(!failed_staging.exists());
    fs::remove_file(failed_source).unwrap();
    fs::remove_file(&output).unwrap();
    fs::remove_file(&source_path).unwrap();
}

#[test]
fn refuses_quantized_gguf_until_source_decoder_is_available() {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen35");
    string(&mut gguf, "expert");
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&256u64.to_le_bytes());
    gguf.extend_from_slice(&21u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    gguf.extend_from_slice(&[0u8; 110]);
    let source_path =
        std::env::temp_dir().join(format!("strata-preview-iq3-{}.gguf", std::process::id()));
    let output =
        std::env::temp_dir().join(format!("strata-preview-iq3-{}.kar", std::process::id()));
    let _ = fs::remove_file(&output);
    fs::write(&source_path, gguf).unwrap();
    assert!(
        prepare_f32(&source_path, &output, 2)
            .unwrap_err()
            .contains("supports only F32")
    );
    assert!(!output.exists());
    fs::remove_file(source_path).unwrap();
}

#[test]
fn prepares_iq3_preview_with_virtual_f32_source_and_provenance() {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen35");
    string(&mut gguf, "expert");
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&256u64.to_le_bytes());
    gguf.extend_from_slice(&21u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for (index, byte) in block[2..66].iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(3);
    }
    block[74] = 0x55;
    gguf.extend_from_slice(&block);
    let base =
        std::env::temp_dir().join(format!("strata-preview-iq3-good-{}", std::process::id()));
    let source_path = base.with_extension("gguf");
    let output = base.with_extension("kar");
    let provenance = output.with_file_name(format!(
        "{}.provenance.json",
        output.file_name().unwrap().to_string_lossy()
    ));
    let _ = fs::remove_file(&output);
    let _ = fs::remove_file(&provenance);
    fs::write(&source_path, gguf).unwrap();
    let identity = derived_iq3::fingerprint(&source_path).unwrap();
    let result = prepare_iq3(&source_path, &output, 2).unwrap();
    assert_eq!(result.archive.source_digest, identity.derived_sha256);
    assert_eq!(result.archive.source_bytes, identity.derived_bytes);
    assert_eq!(
        result.provenance_path.as_deref(),
        Some(provenance.as_path())
    );
    assert_eq!(kar::verify(&output).unwrap(), result.archive);
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(&provenance).unwrap()).unwrap();
    assert_eq!(
        record["original_gguf_sha256"],
        hex::encode(identity.gguf_sha256)
    );
    assert_eq!(
        record["derived_f32_sha256"],
        hex::encode(identity.derived_sha256)
    );
    assert_eq!(record["archive_sha256"], hex::encode(result.archive_digest));
    assert!(result.maximum_relative_l2.is_finite());
    assert_eq!(verify_iq3(&source_path, &output).unwrap(), result.archive);
    let saved_provenance = fs::read(&provenance).unwrap();
    let mut changed = record.clone();
    changed["archive_sha256"] = serde_json::Value::String("00".repeat(32));
    fs::write(&provenance, serde_json::to_vec(&changed).unwrap()).unwrap();
    assert!(
        verify_iq3(&source_path, &output)
            .unwrap_err()
            .contains("provenance differs")
    );
    fs::write(&provenance, saved_provenance).unwrap();
    assert!(verify_iq3(&source_path, &output).is_ok());
    let blocked_output = base.with_file_name(format!(
        "strata-preview-iq3-blocked-{}.kar",
        std::process::id()
    ));
    let blocked_provenance = blocked_output.with_file_name(format!(
        "{}.provenance.json",
        blocked_output.file_name().unwrap().to_string_lossy()
    ));
    let _ = fs::remove_file(&blocked_output);
    fs::write(&blocked_provenance, b"reserved").unwrap();
    assert!(
        prepare_iq3(&source_path, &blocked_output, 2)
            .unwrap_err()
            .contains("provenance destination already exists")
    );
    assert!(!blocked_output.exists());
    fs::remove_file(blocked_provenance).unwrap();
    fs::remove_file(provenance).unwrap();
    fs::remove_file(output).unwrap();
    fs::remove_file(source_path).unwrap();
}

#[test]
fn prepares_and_verifies_mixed_preview_with_each_source_kind() {
    let tensors = [
        ("bf16", 30u32, 320u64, 32u64),
        ("iq3", 21, 0, 256),
        ("f16", 1, 256, 32),
        ("f32", 0, 128, 32),
    ];
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen35");
    for (name, kind, offset, elements) in tensors {
        string(&mut gguf, name);
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&elements.to_le_bytes());
        gguf.extend_from_slice(&kind.to_le_bytes());
        gguf.extend_from_slice(&offset.to_le_bytes());
    }
    gguf.resize(gguf.len().div_ceil(32) * 32, 0);
    let mut payload = vec![0u8; 384];
    payload[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for (index, byte) in payload[2..66].iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(3);
    }
    payload[74] = 0x55;
    let values = [-1.0f32, -0.25, 0.25, 1.0];
    for index in 0..32 {
        let value = values[index % values.len()];
        payload[128 + 4 * index..132 + 4 * index].copy_from_slice(&value.to_le_bytes());
        let f16 = kar_codec::f32_to_f16_bits(value).to_le_bytes();
        payload[256 + 2 * index..258 + 2 * index].copy_from_slice(&f16);
        let bf16 = (value.to_bits() >> 16) as u16;
        payload[320 + 2 * index..322 + 2 * index].copy_from_slice(&bf16.to_le_bytes());
    }
    gguf.extend_from_slice(&payload);
    let base =
        std::env::temp_dir().join(format!("strata-preview-mixed-{}", std::process::id()));
    let source_path = base.with_extension("gguf");
    let output = base.with_extension("kar");
    let provenance = provenance_path(&output).unwrap();
    let _ = fs::remove_file(&output);
    let _ = fs::remove_file(&provenance);
    fs::write(&source_path, gguf).unwrap();
    let identity = derived_mixed::fingerprint(&source_path).unwrap();
    let result = prepare_mixed(&source_path, &output, 2).unwrap();
    assert_eq!(result.archive.source_digest, identity.derived_sha256);
    assert_eq!(result.archive.source_bytes, identity.derived_bytes);
    assert_eq!(result.archive.tensor_count, 4);
    assert_eq!(verify_mixed(&source_path, &output).unwrap(), result.archive);
    assert!(verify_iq3(&source_path, &output).is_err());
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(&provenance).unwrap()).unwrap();
    assert_eq!(record["schema"], "strata-next/mixed-preview-provenance-v1");
    assert_eq!(record["tensors"][0]["source_kind"], 30);
    assert!(result.maximum_relative_l2.is_finite());
    fs::remove_file(provenance).unwrap();
    fs::remove_file(output).unwrap();
    fs::remove_file(source_path).unwrap();
}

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
    let streamed =
        prepare_sharded_streamed(&manifest, &directory, &streamed_output, 2).unwrap();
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
    let sampled =
        crate::kar_quality::analyze(&manifest, &directory, &streamed_output, 2).unwrap();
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
    let reused = crate::kar_quality::analyze_previously_verified(
        &manifest,
        &directory,
        &streamed_output,
        2,
    )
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
fn streamed_preparation_keeps_unsplittable_tensors_exact() {
    let directory =
        std::env::temp_dir().join(format!("strata-stream-raw-{}", std::process::id()));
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
    let comparison =
        crate::kar_overlay::compare(&manifest, &directory, &base, &overlay).unwrap();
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
    assert!(
        (comparison.records[0].overlay_relative_l2 - result.maximum_relative_l2).abs() < 1e-7
    );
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

#[cfg(unix)] // archive preparation is an offline Unix tool
#[test]
fn ple_partition_policy_is_versioned_and_verified() {
    let directory = std::env::temp_dir().join(format!(
        "strata-ple-parts-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&directory).unwrap();
    let ple_values = (0..512)
        .flat_map(|index| ((index as f32 - 255.5) / 256.0).to_le_bytes())
        .collect::<Vec<_>>();
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let dense_values = (0..256)
        .map(|index| (index as f32 - 127.5) / 128.0)
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let files = [
        ("a-ple.gguf", ple_shard(&ple_values)),
        (
            "m-dense.gguf",
            one_shard_with_arch("dense", 0, 256, &dense_values, false),
        ),
        (
            "z-expert.gguf",
            one_shard_with_arch("expert", 21, 256, &block, false),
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
    let archive = directory.join("ple.kar");
    let prepared =
        prepare_sharded_streamed_ple(&manifest, &directory, &archive, 2, 128).unwrap();
    assert_eq!(prepared.archive.tensor_count, 6);
    assert_eq!(
        verify_sharded_streamed_ple(&manifest, &directory, &archive, 2, 128).unwrap(),
        prepared.archive
    );
    assert!(verify_sharded_streamed(&manifest, &directory, &archive, 2).is_err());
    assert!(verify_sharded_streamed_ple(&manifest, &directory, &archive, 2, 256).is_err());
    let provenance: serde_json::Value =
        serde_json::from_slice(&fs::read(prepared.provenance_path.unwrap()).unwrap()).unwrap();
    assert_eq!(
        provenance["schema"],
        "strata-next/sharded-stream-provenance-v5"
    );
    assert_eq!(provenance["ple_part_elements"], 128);
    assert_eq!(
        provenance["partitioned_tensors"][0]["parts"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    let policy = directory.join("candidates.json");
    fs::write(
        &policy,
        serde_json::to_vec(&serde_json::json!({
            "schema": "strata-next/proposed-kar-precision-candidates-v1",
            "source_archive_sha256": hex::encode(prepared.archive_digest),
            "proposed_levels": 3,
            "records": [
                {"name": "dense", "elements": 256},
                {"name": "per_layer_token_embd.weight#strata-part-001-of-004", "elements": 128}
            ],
        }))
        .unwrap(),
    )
    .unwrap();
    let overlay = directory.join("overlay.kar");
    crate::kar_overlay::prepare(&manifest, &directory, &archive, &policy, &overlay).unwrap();
    let selection = crate::kar_overlay::resolve_verified(&archive, &overlay).unwrap();
    assert_eq!(selection.replacement_count, 2);
    assert_eq!(selection.records.len(), 6);
    let memory = crate::kar_memory::plan_selected(&archive, &overlay, 2, 3, 1 << 20).unwrap();
    assert_eq!(memory.record_count, 6);
    assert_eq!(memory.replacement_count, 2);
    assert!(memory.selected_overlay_compressed_bytes > 0);
    assert_eq!(
        memory
            .largest_records
            .iter()
            .filter(|record| record.archive == "overlay")
            .count(),
        2
    );
    assert_eq!(
        memory.selected_compressed_bytes,
        memory.selected_base_compressed_bytes + memory.selected_overlay_compressed_bytes
    );
    let comparison =
        crate::kar_overlay::compare(&manifest, &directory, &archive, &overlay).unwrap();
    assert_eq!(comparison.records.len(), 2);
    assert_eq!(comparison.records[1].elements, 128);
    let sidecar = archive.with_file_name("ple.kar.provenance.json");
    let mut corrupted: serde_json::Value =
        serde_json::from_slice(&fs::read(&sidecar).unwrap()).unwrap();
    corrupted["partitioned_tensors"][0]["parts"][0]["source_byte_offset"] = 4.into();
    fs::write(&sidecar, serde_json::to_vec(&corrupted).unwrap()).unwrap();
    assert!(crate::kar_overlay::compare(&manifest, &directory, &archive, &overlay).is_err());
    fs::remove_dir_all(directory).unwrap();
}
