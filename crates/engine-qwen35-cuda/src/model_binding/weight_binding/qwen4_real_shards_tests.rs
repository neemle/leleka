//! The engine's own binding over the published Qwen4-35B shards, with no device: every layer's dense descriptors,
//! the rows of one linear and one sparse attention layer, the router, PLE and embedding reads.

use super::gdn::GdnMatrixRole as G;
use super::qsa::QsaMatrixRole as Q;
use super::{BoundLayerKind, GrRole, ModelBinding, PleMatrixRole, Qwen4ExpArtifact, ServedArtifact};
use leleka_cuda_driver::{QWEN4_35B, ServingContext};
use leleka_model_format::gguf::VerifiedGgufFile;
use std::path::PathBuf;

/// The shards of `LELEKA_QWEN4_DIR` in name order, with the digests of `LELEKA_QWEN4_SHA256` (comma separated).
fn shards() -> [VerifiedGgufFile; 2] {
    let directory = std::env::var("LELEKA_QWEN4_DIR").expect("LELEKA_QWEN4_DIR names the shard directory");
    let digests = std::env::var("LELEKA_QWEN4_SHA256").expect("LELEKA_QWEN4_SHA256 gives both shard digests");
    let digests: Vec<&str> = digests.split(',').collect();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(directory)
        .expect("the shard directory is readable")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "gguf"))
        .collect();
    paths.sort();
    assert_eq!((paths.len(), digests.len()), (2, 2));
    std::array::from_fn(|number| {
        let digest = format!("sha256:{}", digests[number]);
        VerifiedGgufFile::open(&paths[number], &digest).expect("the shard has its digest")
    })
}

fn bind() -> ModelBinding {
    let [first, second] = shards();
    let artifact = Qwen4ExpArtifact::bind(first, second).expect("the published shards bind");
    let serving = ServingContext::trained().with_kernel_set(&QWEN4_35B);
    let settings = std::sync::Arc::new(crate::settings::Settings::from_environment());
    ModelBinding::from_artifact(ServedArtifact::new(artifact, serving, settings)).expect("the engine binds them")
}

fn read_linear_layer(binding: &ModelBinding, layer: u32, rows_too: bool) {
    let weights = binding.gdn_weights(layer).unwrap_or_else(|e| panic!("layer {layer}: {e:?}"));
    for role in [G::Qkv, G::Z, G::Alpha, G::Beta, G::Out].into_iter().filter(|_| rows_too) {
        let rows = weights.shape(role).1;
        binding.gdn_matrix_block(&weights, role, 0, rows).unwrap_or_else(|e| panic!("{layer} {role:?}: {e:?}"));
    }
}

fn read_sparse_layer(binding: &ModelBinding, layer: u32, rows_too: bool) {
    let weights = binding.qsa_weights(layer).unwrap_or_else(|e| panic!("layer {layer}: {e:?}"));
    for role in [Q::Q, Q::K, Q::V, Q::IndexQ, Q::IndexK, Q::Out].into_iter().filter(|_| rows_too) {
        let rows = weights.shape(role).1;
        binding.qsa_matrix_block(&weights, role, 0, rows).unwrap_or_else(|e| panic!("{layer} {role:?}: {e:?}"));
    }
}

#[test]
#[ignore = "needs the published Qwen4-35B shards: set LELEKA_QWEN4_DIR and LELEKA_QWEN4_SHA256"]
fn the_engine_binds_the_published_dense_weights_by_the_kernel_sets_widths() {
    let binding = bind();
    assert_eq!(binding.layer_count(), 40);
    for layer in 0..40 {
        match binding.ordered_layers()[layer as usize].kind() {
            BoundLayerKind::Gdn => read_linear_layer(&binding, layer, layer == 0),
            BoundLayerKind::Qsa => read_sparse_layer(&binding, layer, layer == 3),
        }
        let route = binding.moe_route_weights(layer).unwrap_or_else(|e| panic!("router {layer}: {e:?}"));
        binding.moe_route_matrix_block(&route, 0, 256).unwrap_or_else(|e| panic!("router {layer}: {e:?}"));
    }
    binding.validate_dense_sources().expect("dense sources");
    binding.validate_ple_sources().expect("PLE sources");
    let ple = binding.ple_weights().expect("PLE vectors");
    for role in [PleMatrixRole::Key, PleMatrixRole::Value] {
        binding.ple_matrix_full(&ple, role).unwrap_or_else(|e| panic!("{role:?}: {e:?}"));
    }
    assert_eq!(binding.embedding_row(0).expect("an embedding row").len(), 2048);
    let last = binding.input_constants().ple_rows() - 1;
    assert_eq!(binding.ple_row(last).expect("a PLE row").len(), 128);
    binding.gr_weights(GrRole::Final).expect("the BF16 output hc matrices");
    // the layers' hc matrices are Q8_0 and are read as BF16 words (nearest, ties to even)
    for role in [GrRole::Attention(0), GrRole::Ffn(39)] {
        let weights = binding.gr_weights(role).unwrap_or_else(|e| panic!("{role:?}: {e:?}"));
        assert_eq!((weights.down().len(), weights.up().len()), (256 * 8192, 256 * 8192));
        assert_eq!(weights.inject().map(<[u16]>::len), Some(4 * 8192));
    }
}
