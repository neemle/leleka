//! The inventory and topology of Qwen4-35B-A3B checked against the facts of the published GGUF headers.

use super::{
    BTreeMap, BindingError, LayerRole, LogicalShardView, MetadataSnapshot, MetadataValue, PinnedModel, TensorIndex,
    TensorRole, topology, validate_role_inventory,
};
use crate::gguf::{Summary, TensorInfo, block_geometry};
use leleka_model_profile::QWEN4_35B;

mod header;

fn push(index: &mut TensorIndex, name: String, kind: u32, dimensions: &[u64]) {
    let (elements, bytes) = block_geometry(kind).unwrap();
    let size = dimensions.iter().product::<u64>() / elements * bytes;
    let offset = index.tensors.last().map_or(0, |last| last.offset + last.bytes);
    index.summary.file_size = offset + size;
    index.tensors.push(TensorInfo { name, dimensions: dimensions.to_vec(), kind, offset, bytes: size });
}

fn empty_index() -> TensorIndex {
    let summary = Summary {
        tensors: 0,
        metadata: 0,
        architecture: None,
        split_no: None,
        split_count: None,
        split_tensors_count: None,
        data_start: 0,
        file_size: 0,
        types: BTreeMap::new(),
    };
    TensorIndex { summary, tensors: Vec::new() }
}

fn published_indexes() -> [TensorIndex; 2] {
    let mut indexes = [empty_index(), empty_index()];
    for (name, kind, dimensions, shard) in header::GLOBALS {
        push(&mut indexes[usize::from(shard)], name.to_owned(), kind, dimensions);
    }
    for (name, dimensions, kinds) in header::BLOCKS {
        for (block, kind) in kinds.iter().enumerate().filter(|(_, kind)| **kind != u8::MAX) {
            push(&mut indexes[0], format!("blk.{block}.{name}"), u32::from(*kind), dimensions);
        }
    }
    indexes
}

fn snapshot(values: BTreeMap<String, MetadataValue>) -> MetadataSnapshot {
    MetadataSnapshot {
        architecture: Some("qwen4exp".to_owned()),
        split_no: Some(0),
        split_count: Some(2),
        split_tensors_count: Some(912),
        values,
        tokenizer: None,
    }
}

#[test]
fn every_published_tensor_has_a_role_with_its_shape_and_kind() {
    let model = PinnedModel::of_set(&QWEN4_35B);
    let [first, second] = published_indexes();
    assert_eq!((first.tensors.len(), second.tensors.len(), model.tensor_total()), (911, 1, 912));
    let views = [
        LogicalShardView { index: &first, metadata: snapshot(BTreeMap::new()) },
        LogicalShardView { index: &second, metadata: snapshot(BTreeMap::new()) },
    ];
    let roles = validate_role_inventory(&views, &model).unwrap();
    assert_eq!(roles.len(), 912);
    let predictor = roles.keys().filter(|role| matches!(role, TensorRole::Layer { layer: 40, .. }));
    assert_eq!(predictor.count(), 30);
    assert!(roles.contains_key(&TensorRole::Layer { layer: 0, role: LayerRole::AttnQkvGate }));
}

fn published_metadata() -> BTreeMap<String, MetadataValue> {
    let model = PinnedModel::of_set(&QWEN4_35B);
    let mut values = header_numbers();
    let ratios = (0..41).map(|block| if block % 4 == 3 || block == 40 { 4 } else { 0 }).collect();
    let ngram = &model.files.ngram;
    for (key, array) in [
        ("attention.compress_ratios", ratios),
        ("rope.dimension_sections", vec![11, 11, 10, 0]),
        ("ple.layers", vec![1]),
        ("ple.head_offsets", ngram.head_offsets()),
        ("ple.head_vocab_sizes", ngram.head_vocab_sizes.clone()),
        ("ple.layer_multipliers", ngram.layer_multipliers.clone()),
    ] {
        values.insert(format!("qwen4exp.{key}"), MetadataValue::UnsignedArray(array));
    }
    for (key, value) in [("attention.layer_norm_rms_epsilon", 1.0e-6), ("rope.freq_base", 1.0e7)] {
        values.insert(format!("qwen4exp.{key}"), MetadataValue::Float(value));
    }
    values
}

/// The unsigned `qwen4exp.` keys of the published header.
const HEADER_NUMBERS: [(&str, u64); 29] = [
    ("block_count", 41),
    ("context_length", 1_048_576),
    ("embedding_length", 2048),
    ("full_attention_interval", 4),
    ("expert_count", 256),
    ("expert_used_count", 8),
    ("expert_feed_forward_length", 512),
    ("expert_shared_feed_forward_length", 512),
    ("attention.head_count", 16),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 256),
    ("attention.value_length", 256),
    ("hyper_connection.count", 4),
    ("hyper_connection.low_rank", 256),
    ("rope.dimension_count", 64),
    ("attention.indexer.head_count", 4),
    ("attention.indexer.key_length", 128),
    ("attention.indexer.top_k", 2048),
    ("ssm.conv_kernel", 4),
    ("ssm.state_size", 128),
    ("ssm.group_count", 16),
    ("ssm.time_step_rank", 32),
    ("ssm.inner_size", 4096),
    ("embedding_length_per_layer_input", 128),
    ("ple.ngram_size", 3),
    ("ple.heads_per_ngram", 8),
    ("ple.conv_kernel", 4),
    ("ple.eos_token_id", 248_044),
    ("ple.image_token_id", 248_056),
];

fn header_numbers() -> BTreeMap<String, MetadataValue> {
    HEADER_NUMBERS.into_iter().map(|(key, value)| (format!("qwen4exp.{key}"), MetadataValue::Unsigned(value))).collect()
}

#[test]
fn the_published_metadata_is_the_compiled_shape_and_a_foreign_value_is_named() {
    let mut values = published_metadata();
    assert!(topology(&snapshot(values.clone())).is_ok());
    values.insert("qwen4exp.hyper_connection.low_rank".to_owned(), MetadataValue::Unsigned(320));
    assert!(matches!(topology(&snapshot(values)), Err(BindingError::Metadata("qwen4exp.hyper_connection.low_rank"))));
}
