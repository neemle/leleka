use super::pinned_model::PinnedModel;
use super::{LayerRole, Qwen4ExpArtifact, TensorRole, routed_expert_bytes};
use crate::gguf::VerifiedGgufFile;
use leleka_model_profile::QWEN4_35B;
use std::path::PathBuf;

fn shards() -> [VerifiedGgufFile; 2] {
    let directory = std::env::var("LELEKA_QWEN4_DIR").expect("LELEKA_QWEN4_DIR names the shard directory");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(directory)
        .expect("the shard directory is readable")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "gguf"))
        .collect();
    paths.sort();
    let pinned = PinnedModel::of_set(&QWEN4_35B).files.shards;
    assert_eq!(paths.len(), pinned.len());
    std::array::from_fn(|number| {
        let digest = format!("sha256:{}", pinned[number].sha256);
        VerifiedGgufFile::open(&paths[number], &digest).expect("the shard has its pinned digest")
    })
}

fn stream_whole(artifact: &mut Qwen4ExpArtifact, layer: u8, role: LayerRole, rows: u64) -> usize {
    let mut bytes = 0;
    let role = TensorRole::Layer { layer, role };
    artifact
        .stream_rows(role, 0, rows, |chunk| {
            bytes += chunk.len();
            Ok(())
        })
        .unwrap_or_else(|error| panic!("{role:?}: {error}"));
    bytes
}

#[test]
#[ignore = "needs the published Qwen4-35B shards: set LELEKA_QWEN4_DIR"]
fn the_header_of_the_published_shard_0_gives_the_size_of_the_bank_the_loader_maps() {
    let directory = PathBuf::from(std::env::var("LELEKA_QWEN4_DIR").expect("LELEKA_QWEN4_DIR names the shards"));
    let first = directory.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf");
    let planned = routed_expert_bytes(&first, QWEN4_35B.geometry.trunk_layers).expect("the header names the bank");
    let [first, second] = shards();
    let mut artifact = Qwen4ExpArtifact::bind(first, second).expect("the published shards bind");
    let report = artifact.load_mapped_expert_source().expect("the routed banks are admitted");
    assert_eq!(planned, report.source_bytes);
}

#[test]
#[ignore = "needs the published Qwen4-35B shards: set LELEKA_QWEN4_DIR"]
fn the_published_shards_bind_and_admit_their_expert_banks_and_matrices() {
    let [first, second] = shards();
    let mut artifact = Qwen4ExpArtifact::bind(first, second).expect("the published shards bind");
    assert_eq!(artifact.tokenizer().pre, "qwen4");
    let report = artifact.load_mapped_expert_source().expect("the routed banks are admitted");
    assert_eq!(report.bank_count, 120);
    assert_eq!(artifact.resident_expert_bank_lease().expect("a lease").bank_count(), 120);
    assert!(artifact.file_expert_source_lease().is_ok());
    let g = &QWEN4_35B.geometry;
    let width = u64::from(g.ssm_conv_channels() + g.ssm_value_width());
    assert!(stream_whole(&mut artifact, 0, LayerRole::AttnQkvGate, width) > 0);
    let rank = u64::from(g.hc_low_rank + g.hc_count);
    assert!(stream_whole(&mut artifact, 0, LayerRole::HcAttnDownInject, rank) > 0);
}
