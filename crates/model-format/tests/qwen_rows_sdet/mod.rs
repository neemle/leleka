//! New contiguous encoded-span gates only. Tiny verified files are private
//! cfg(test) owners, never production model identities or numerical oracles.
use super::*;
use crate::gguf::with_test_stream_buffer;

const ROWS: u64 = 70;
const FORMATS: [(u32, u64); 13] = [
    (0, 1024),
    (1, 512),
    (8, 272),
    (12, 144),
    (13, 176),
    (14, 210),
    (18, 98),
    (20, 144),
    (21, 110),
    (22, 82),
    (23, 136),
    (30, 512),
    (42, 72),
];
const SPANS: [(u64, u64); 4] = [(0, 64), (63, 7), (64, 6), (69, 1)];
const LARGE: TensorRole = TensorRole::Global(GlobalRole::Output);
const EXPERT: TensorRole = TensorRole::Layer { layer: 0, role: LayerRole::FfnUpExperts };
const VECTOR: TensorRole = TensorRole::Global(GlobalRole::OutputHcNorm);
const PLE: TensorRole = TensorRole::Global(GlobalRole::PerLayerTokenEmbedding);

fn matrix(number: usize) -> TensorRole {
    TensorRole::Layer { layer: number as u8, role: LayerRole::FfnUpShared }
}

/// Every packed format as a rank-2 tile, then a large tile, an expert bank and a vector.
fn tile_tensors() -> Vec<(String, u32, Vec<u64>)> {
    let mut tensors = FORMATS
        .iter()
        .map(|&(kind, _)| (format!("fixture.tile.kind{kind}"), kind, vec![256, ROWS]))
        .collect::<Vec<_>>();
    tensors.extend([
        ("fixture.tile.large".to_owned(), 0, vec![512, ROWS]),
        ("fixture.tile.experts".to_owned(), 14, vec![256, ROWS, 3]),
        ("fixture.tile.vector".to_owned(), 0, vec![256]),
    ]);
    tensors
}

fn tiny_tiles() -> (Qwen4ExpArtifact, [TinyOwner; 2]) {
    let first = TinyOwner::new(0, &tile_tensors(), BTreeMap::new());
    let second = TinyOwner::new(1, &[("fixture.tile.ple".to_owned(), 20, vec![160, ROWS])], BTreeMap::new());
    let owners = [first.open(), second.open()];
    let mut roles = BTreeMap::new();
    for number in 0..13 {
        roles.insert(matrix(number), resolved(&owners[0], 0, number));
    }
    roles.insert(LARGE, resolved(&owners[0], 0, 13));
    roles.insert(EXPERT, resolved(&owners[0], 0, 14));
    roles.insert(VECTOR, resolved(&owners[0], 0, 15));
    roles.insert(PLE, resolved(&owners[1], 1, 0));
    let metadata = snapshots();
    (
        Qwen4ExpArtifact {
            shards: owners,
            topology: topology(&metadata[0]).unwrap(),
            tokenizer: metadata.into_iter().next().unwrap().tokenizer.unwrap(),
            roles,
            resident_experts: None,
            expert_override: None,
            expert_form: None,
        },
        [first, second],
    )
}

// Independent literal fixture emission contract, not either row-read product.
fn literal_bytes(start: u64, length: u64, tensor: u64, shard: u64) -> Vec<u8> {
    (start..start + length).map(|i| ((i * 17 + tensor * 43 + shard * 97) % 251) as u8).collect()
}

fn rows(artifact: &mut Qwen4ExpArtifact, role: TensorRole, first: u64, count: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    artifact
        .stream_rows(role, first, count, |chunk| {
            assert!(!chunk.is_empty() && chunk.len() <= 65536);
            bytes.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    bytes
}

mod file_size_mutation_is_refused;
mod matrix_and_secondary_spans_equal;
