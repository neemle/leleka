//! Metadata checks for the two shards: split numbers in index and metadata, required key readers,
//! the model topology read from metadata, and the special token ids of the tokenizer.

use super::{
    BindingError, MetadataSnapshot, MetadataValue, PinnedModel, Qwen4ExpTopology, TokenizerMetadata, VerifiedGgufFile,
};
use leleka_model_profile::{Geometry, KernelSet, NgramHash, TensorLayout};

pub(super) fn validate_owner_index_split(owners: &[VerifiedGgufFile; 2]) -> Result<(), BindingError> {
    let model = PinnedModel::by_tensor_total(owners[0].index().summary.split_tensors_count);
    for (number, owner) in owners.iter().enumerate() {
        let summary = &owner.index().summary;
        if summary.split_no != Some(number as u64) {
            return Err(BindingError::Split("split.no"));
        }
        if summary.split_count != Some(2) {
            return Err(BindingError::Split("split.count"));
        }
        if summary.split_tensors_count != Some(model.tensor_total()) {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    for (number, owner) in owners.iter().enumerate() {
        if Some(owner.index().tensors.len()) != model.shard_tensors(number) {
            return Err(BindingError::Split("indexed_tensor_count"));
        }
    }
    Ok(())
}

pub(super) fn validate_owner_metadata_split(metadata: &[MetadataSnapshot; 2]) -> Result<(), BindingError> {
    let model = PinnedModel::by_tensor_total(metadata[0].split_tensors_count);
    for (number, snapshot) in metadata.iter().enumerate() {
        if snapshot.split_no != Some(number as u64) {
            return Err(BindingError::Split("split.no"));
        }
        if snapshot.split_count != Some(2) {
            return Err(BindingError::Split("split.count"));
        }
        if snapshot.split_tensors_count != Some(model.tensor_total()) {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    Ok(())
}

pub(super) fn required_uint(metadata: &MetadataSnapshot, key: &'static str) -> Result<u64, BindingError> {
    match metadata.values.get(key) {
        Some(MetadataValue::Unsigned(value)) => Ok(*value),
        Some(MetadataValue::Signed(value)) if *value >= 0 => Ok(*value as u64),
        _ => Err(BindingError::Metadata(key)),
    }
}

pub(super) fn required_u32(metadata: &MetadataSnapshot, key: &'static str, expected: u32) -> Result<u32, BindingError> {
    let value = required_uint(metadata, key)?;
    if value != u64::from(expected) {
        return Err(BindingError::Metadata(key));
    }
    Ok(expected)
}

pub(super) fn required_float(metadata: &MetadataSnapshot, key: &'static str) -> Result<f64, BindingError> {
    match metadata.values.get(key) {
        Some(MetadataValue::Float(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        Some(MetadataValue::Unsigned(value)) if *value > 0 => Ok(*value as f64),
        Some(MetadataValue::Signed(value)) if *value > 0 => Ok(*value as f64),
        _ => Err(BindingError::Metadata(key)),
    }
}

pub(super) fn required_array(
    metadata: &MetadataSnapshot,
    key: &'static str,
    expected: &[u64],
) -> Result<Vec<u64>, BindingError> {
    let values = match metadata.values.get(key) {
        Some(MetadataValue::UnsignedArray(values)) => values.clone(),
        Some(MetadataValue::SignedArray(values)) => values
            .iter()
            .map(|value| u64::try_from(*value).map_err(|_| BindingError::Metadata(key)))
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(BindingError::Metadata(key)),
    };
    if values != expected {
        return Err(BindingError::Metadata(key));
    }
    Ok(values)
}

/// The pinned values of the array keys of the model profile.
const PLE_HEAD_OFFSETS: [u64; 16] = [
    0,
    20_000_003,
    40_000_026,
    60_000_059,
    80_000_106,
    100_000_165,
    120_000_228,
    140_000_297,
    160_000_374,
    180_000_455,
    200_000_548,
    220_000_655,
    240_000_802,
    260_000_955,
    280_001_114,
    300_001_275,
];
const PLE_HEAD_VOCAB_SIZES: [u64; 16] = [
    20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069, 20_000_077, 20_000_081,
    20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159, 20_000_161, 20_000_171,
];
const PLE_LAYER_MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

/// The starting value of a topology under construction: every field is replaced by `topology`, in the order of the
/// profile's error precedence, and no blank topology is ever returned.
const BLANK_TOPOLOGY: Qwen4ExpTopology = Qwen4ExpTopology {
    architecture: String::new(),
    block_count: 0,
    embedding_length: 0,
    context_length: 0,
    compression_ratios: Vec::new(),
    full_attention_interval: 0,
    expert_count: 0,
    expert_used_count: 0,
    expert_feed_forward_length: 0,
    expert_shared_feed_forward_length: 0,
    attention_head_count: 0,
    attention_head_count_kv: 0,
    attention_key_length: 0,
    attention_value_length: 0,
    rms_epsilon: 0.0,
    hc_count: 0,
    hc_low_rank: 0,
    rope_dimension_count: 0,
    rope_dimension_sections: Vec::new(),
    rope_frequency_base: 0.0,
    indexer_head_count: 0,
    indexer_key_length: 0,
    indexer_top_k: 0,
    ssm_conv_kernel: 0,
    ssm_state_size: 0,
    ssm_group_count: 0,
    ssm_time_step_rank: 0,
    ssm_inner_size: 0,
    per_layer_embedding_length: 0,
    ple_layers: Vec::new(),
    ple_ngram_size: 0,
    ple_heads_per_ngram: 0,
    ple_conv_kernel: 0,
    ple_eos_token_id: 0,
    ple_image_token_id: 0,
    ple_head_offsets: Vec::new(),
    ple_head_vocab_sizes: Vec::new(),
    ple_layer_multipliers: Vec::new(),
};

pub(super) fn topology(metadata: &MetadataSnapshot) -> Result<Qwen4ExpTopology, BindingError> {
    if metadata.architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    let mut t = BLANK_TOPOLOGY;
    t.architecture = "qwen4exp".to_owned();
    let model = PinnedModel::of_set(KernelSet::nearest(|key| shape_value(metadata, key)));
    let g = model.geometry;
    read_shape(&mut t, metadata, g)?;
    read_experts(&mut t, metadata, g)?;
    read_attention(&mut t, metadata, g)?;
    read_rope(&mut t, metadata, g)?;
    read_indexer(&mut t, metadata, g)?;
    read_ssm(&mut t, metadata, g)?;
    read_ple(&mut t, metadata, &model.files.ngram)?;
    t.context_length = required_u32(metadata, "qwen4exp.context_length", g.context_length)?;
    Ok(t)
}

fn shape_value(metadata: &MetadataSnapshot, key: &str) -> Option<u64> {
    match metadata.values.get(format!("qwen4exp.{key}").as_str())? {
        MetadataValue::Unsigned(value) => Some(*value),
        MetadataValue::Signed(value) => u64::try_from(*value).ok(),
        _ => None,
    }
}

fn read_shape(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, g: &Geometry) -> Result<(), BindingError> {
    t.block_count = required_u32(metadata, "qwen4exp.block_count", g.file_blocks())?;
    t.embedding_length = required_u32(metadata, "qwen4exp.embedding_length", g.embedding_length)?;
    let sparse = |layer| layer >= g.trunk_layers || g.is_full_attention(layer);
    let ratio = u64::from(g.indexer_block);
    let pattern = (0..g.file_blocks()).map(|layer| if sparse(layer) { ratio } else { 0 }).collect::<Vec<_>>();
    t.compression_ratios = required_array(metadata, "qwen4exp.attention.compress_ratios", &pattern)?;
    t.full_attention_interval = required_u32(metadata, "qwen4exp.full_attention_interval", g.full_attention_interval)?;
    Ok(())
}

fn read_experts(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, g: &Geometry) -> Result<(), BindingError> {
    t.expert_count = required_u32(metadata, "qwen4exp.expert_count", g.expert_count)?;
    t.expert_used_count = required_u32(metadata, "qwen4exp.expert_used_count", g.experts_used)?;
    t.expert_feed_forward_length =
        required_u32(metadata, "qwen4exp.expert_feed_forward_length", g.expert_feed_forward)?;
    t.expert_shared_feed_forward_length =
        required_u32(metadata, "qwen4exp.expert_shared_feed_forward_length", g.shared_feed_forward)?;
    Ok(())
}

fn read_attention(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, g: &Geometry) -> Result<(), BindingError> {
    t.attention_head_count = required_u32(metadata, "qwen4exp.attention.head_count", g.attention_heads)?;
    t.attention_head_count_kv = required_u32(metadata, "qwen4exp.attention.head_count_kv", g.attention_kv_heads)?;
    t.attention_key_length = required_u32(metadata, "qwen4exp.attention.key_length", g.attention_head_dim)?;
    t.attention_value_length = required_u32(metadata, "qwen4exp.attention.value_length", g.attention_head_dim)?;
    t.rms_epsilon = required_float(metadata, "qwen4exp.attention.layer_norm_rms_epsilon")?;
    if (t.rms_epsilon - 1.0e-6).abs() > 1.0e-12 {
        return Err(BindingError::Metadata("qwen4exp.attention.layer_norm_rms_epsilon"));
    }
    Ok(())
}

fn read_rope(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, g: &Geometry) -> Result<(), BindingError> {
    t.hc_count = required_u32(metadata, "qwen4exp.hyper_connection.count", g.hc_count)?;
    t.hc_low_rank = required_u32(metadata, "qwen4exp.hyper_connection.low_rank", g.hc_low_rank)?;
    t.rope_dimension_count = required_u32(metadata, "qwen4exp.rope.dimension_count", g.rope_dimensions)?;
    t.rope_dimension_sections = required_array(metadata, "qwen4exp.rope.dimension_sections", &[11, 11, 10, 0])?;
    t.rope_frequency_base = required_float(metadata, "qwen4exp.rope.freq_base")?;
    if t.rope_frequency_base != 10_000_000.0 {
        return Err(BindingError::Metadata("qwen4exp.rope.freq_base"));
    }
    Ok(())
}

fn read_indexer(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, g: &Geometry) -> Result<(), BindingError> {
    t.indexer_head_count = required_u32(metadata, "qwen4exp.attention.indexer.head_count", g.indexer_heads)?;
    t.indexer_key_length = required_u32(metadata, "qwen4exp.attention.indexer.key_length", g.indexer_key_length)?;
    t.indexer_top_k = required_u32(metadata, "qwen4exp.attention.indexer.top_k", g.indexer_top_k)?;
    Ok(())
}

fn read_ssm(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, g: &Geometry) -> Result<(), BindingError> {
    t.ssm_conv_kernel = required_u32(metadata, "qwen4exp.ssm.conv_kernel", g.ssm_conv_kernel)?;
    t.ssm_state_size = required_u32(metadata, "qwen4exp.ssm.state_size", g.ssm_state_size)?;
    t.ssm_group_count = required_u32(metadata, "qwen4exp.ssm.group_count", g.ssm_group_count)?;
    t.ssm_time_step_rank = required_u32(metadata, "qwen4exp.ssm.time_step_rank", g.ssm_value_heads)?;
    t.ssm_inner_size = required_u32(metadata, "qwen4exp.ssm.inner_size", g.ssm_value_width())?;
    t.per_layer_embedding_length =
        required_u32(metadata, "qwen4exp.embedding_length_per_layer_input", g.ple_row_width)?;
    Ok(())
}

fn read_ple(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot, ngram: &NgramHash) -> Result<(), BindingError> {
    t.ple_layers = required_array(metadata, "qwen4exp.ple.layers", &[1])?;
    t.ple_ngram_size = required_u32(metadata, "qwen4exp.ple.ngram_size", 3)?;
    t.ple_heads_per_ngram = required_u32(metadata, "qwen4exp.ple.heads_per_ngram", 8)?;
    t.ple_conv_kernel = required_u32(metadata, "qwen4exp.ple.conv_kernel", 4)?;
    t.ple_eos_token_id = required_u32(metadata, "qwen4exp.ple.eos_token_id", 248_044)?;
    t.ple_image_token_id = required_u32(metadata, "qwen4exp.ple.image_token_id", 248_056)?;
    t.ple_head_offsets = required_array(metadata, "qwen4exp.ple.head_offsets", &ngram.head_offsets())?;
    t.ple_head_vocab_sizes = required_array(metadata, "qwen4exp.ple.head_vocab_sizes", &ngram.head_vocab_sizes)?;
    t.ple_layer_multipliers = required_array(metadata, "qwen4exp.ple.layer_multipliers", &ngram.layer_multipliers)?;
    Ok(())
}

/// The merged files state no BOS id; one that is present must still be the pad id.
pub(super) fn validate_tokenizer(tokenizer: &TokenizerMetadata, layout: TensorLayout) -> Result<(), BindingError> {
    let id = |name: &str| tokenizer.special_ids.get(name).copied();
    let optional = layout == TensorLayout::Merged && id("tokenizer.ggml.bos_token_id").is_none();
    if !optional && id("tokenizer.ggml.bos_token_id") != Some(248_044) {
        return Err(BindingError::Tokenizer("tokenizer.ggml.bos_token_id"));
    }
    if id("tokenizer.ggml.padding_token_id") != Some(248_044) {
        return Err(BindingError::Tokenizer("tokenizer.ggml.padding_token_id"));
    }
    if id("tokenizer.ggml.eos_token_id") != Some(248_046) {
        return Err(BindingError::Tokenizer("tokenizer.ggml.eos_token_id"));
    }
    Ok(())
}
