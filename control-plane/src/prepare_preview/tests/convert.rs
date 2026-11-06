//! Volume preflight, f32 tensor conversion and the refusal of quantized sources.

use super::super::*;
use super::fixtures::{align_data, header_with_arch, string, tensor_entry};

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

fn two_f32_source() -> Vec<u8> {
    let mut gguf = header_with_arch(2);
    for (name, offset) in [("first", 0u64), ("second", 128)] {
        tensor_entry(&mut gguf, name, 32, 0, offset);
    }
    align_data(&mut gguf);
    for index in 0..64 {
        let value = [-1.0f32, -0.25, 0.25, 1.0][index % 4];
        gguf.extend_from_slice(&value.to_le_bytes());
    }
    gguf
}

fn staging_of(output: &Path) -> PathBuf {
    output.with_file_name(format!(
        "{}.parts-{}",
        output.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ))
}

fn assert_nan_tensor_is_refused(gguf: &[u8]) {
    let failed_source =
        std::env::temp_dir().join(format!("strata-preview-bad-{}.gguf", std::process::id()));
    let failed_output =
        std::env::temp_dir().join(format!("strata-preview-bad-{}.kar", std::process::id()));
    let _ = fs::remove_file(&failed_output);
    let mut broken = gguf.to_vec();
    let last = broken.len() - 4;
    broken[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&failed_source, broken).unwrap();
    assert!(
        prepare_f32(&failed_source, &failed_output, 2)
            .unwrap_err()
            .contains("invalid KAR normalization input")
    );
    assert!(!failed_output.exists());
    assert!(!staging_of(&failed_output).exists());
    fs::remove_file(failed_source).unwrap();
}

#[test]
fn converts_two_small_f32_gguf_tensors_and_rejects_duplicate_output() {
    let gguf = two_f32_source();
    let source_path =
        std::env::temp_dir().join(format!("strata-preview-{}.gguf", std::process::id()));
    let output = std::env::temp_dir().join(format!("strata-preview-{}.kar", std::process::id()));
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
    assert!(!staging_of(&output).exists());
    assert!(prepare_f32(&source_path, &output, 2).is_err());
    assert!(!staging_of(&output).exists());
    assert_nan_tensor_is_refused(&gguf);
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
