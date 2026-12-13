//! Which files an arm takes from a manifest, and how large the bank they make is.

use super::{ExpertArm, ExpertWeightsRequest, ManifestFile};
use std::path::PathBuf;

fn request(arm: ExpertArm) -> ExpertWeightsRequest {
    ExpertWeightsRequest { directory: PathBuf::from("weights"), arm }
}

fn file(name: &str, rows: u64, cols: u64) -> ManifestFile {
    ManifestFile { name: name.to_owned(), experts: 256, rows, cols, bytes: 0, sha256: String::new() }
}

fn layer(layer: u32, suffix: &str) -> Vec<ManifestFile> {
    ["gate", "up", "down"]
        .iter()
        .map(|role| {
            let (rows, cols) = if *role == "down" { (2048, 512) } else { (512, 2048) };
            file(&format!("blk.{layer}.ffn_{role}.{suffix}"), rows, cols)
        })
        .collect()
}

#[test]
fn an_arm_takes_the_files_of_its_stages_for_the_layers_present() {
    let files: Vec<ManifestFile> = [layer(19, "ref"), layer(19, "tr1"), layer(19, "tr2"), layer(20, "tr1")].concat();
    let (tensors, used) = request(ExpertArm::Trellis).select(&files, 40).unwrap();
    assert_eq!((tensors.len(), used.len()), (6, 6));
    assert_eq!(tensors[0].layer, 19);
    // Layer 20 has no correction stage.
    assert!(request(ExpertArm::CorrectedTrellis).select(&files, 40).is_err());
    let (tensors, used) = request(ExpertArm::CorrectedTrellis).select(&files[..9], 40).unwrap();
    assert_eq!((tensors.len(), tensors[2].stages.len(), used.len()), (3, 2, 6));
}

#[test]
fn a_manifest_without_the_arm_is_refused() {
    assert!(request(ExpertArm::Reference).select(&layer(0, "tr1"), 40).is_err());
}

#[test]
fn a_built_tensor_takes_34_bytes_per_32_weights() {
    let (tensors, used) = request(ExpertArm::CorrectedTrellis)
        .select(&[layer(0, "tr1"), layer(0, "tr2")].concat(), 40)
        .unwrap();
    let built: u64 = used.iter().step_by(2).map(|f| f.experts * f.rows * (f.cols / 256) * 8 * 34).sum();
    assert_eq!((tensors.len(), built), (3, 3 * 256 * 1_048_576 / 32 * 34));
}
