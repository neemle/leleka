//! The versioned PLE partition policy.

use super::super::*;
use super::fixtures::{one_shard_with_arch, string};
use crate::model::ModelFile;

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
    let prepared = prepare_sharded_streamed_ple(&manifest, &directory, &archive, 2, 128).unwrap();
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
