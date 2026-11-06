//! Previews prepared from virtual f32, mixed and per-kind sources.

use super::super::*;
use super::fixtures::string;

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
    let base = std::env::temp_dir().join(format!("strata-preview-iq3-good-{}", std::process::id()));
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
    let base = std::env::temp_dir().join(format!("strata-preview-mixed-{}", std::process::id()));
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
