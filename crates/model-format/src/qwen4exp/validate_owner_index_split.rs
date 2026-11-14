//! Pinned-profile metadata checks for the two shards: split numbers in index and metadata, required key readers,
//! the model topology read from metadata, and the special token ids of the tokenizer.

use super::{BindingError, MetadataSnapshot, MetadataValue, Qwen4ExpTopology, TokenizerMetadata, VerifiedGgufFile};

pub(super) fn validate_owner_index_split(owners: &[VerifiedGgufFile; 2]) -> Result<(), BindingError> {
    for (number, owner) in owners.iter().enumerate() {
        let summary = &owner.index().summary;
        if summary.split_no != Some(number as u64) {
            return Err(BindingError::Split("split.no"));
        }
        if summary.split_count != Some(2) {
            return Err(BindingError::Split("split.count"));
        }
        if summary.split_tensors_count != Some(1224) {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    for (number, owner) in owners.iter().enumerate() {
        let expected = if number == 0 { 1223 } else { 1 };
        if owner.index().tensors.len() != expected {
            return Err(BindingError::Split("indexed_tensor_count"));
        }
    }
    Ok(())
}

pub(super) fn validate_owner_metadata_split(metadata: &[MetadataSnapshot; 2]) -> Result<(), BindingError> {
    for (number, snapshot) in metadata.iter().enumerate() {
        if snapshot.split_no != Some(number as u64) {
            return Err(BindingError::Split("split.no"));
        }
        if snapshot.split_count != Some(2) {
            return Err(BindingError::Split("split.count"));
        }
        if snapshot.split_tensors_count != Some(1224) {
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
    read_shape(&mut t, metadata)?;
    read_experts(&mut t, metadata)?;
    read_attention(&mut t, metadata)?;
    read_rope(&mut t, metadata)?;
    read_indexer(&mut t, metadata)?;
    read_ssm(&mut t, metadata)?;
    read_ple(&mut t, metadata)?;
    t.context_length = required_u32(metadata, "qwen4exp.context_length", 262_144)?;
    Ok(t)
}

fn read_shape(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.block_count = required_u32(metadata, "qwen4exp.block_count", 48)?;
    t.embedding_length = required_u32(metadata, "qwen4exp.embedding_length", 2560)?;
    let pattern = (0..48).map(|layer| if layer % 4 == 3 { 4 } else { 0 }).collect::<Vec<_>>();
    t.compression_ratios = required_array(metadata, "qwen4exp.attention.compress_ratios", &pattern)?;
    t.full_attention_interval = required_u32(metadata, "qwen4exp.full_attention_interval", 4)?;
    Ok(())
}

fn read_experts(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.expert_count = required_u32(metadata, "qwen4exp.expert_count", 512)?;
    t.expert_used_count = required_u32(metadata, "qwen4exp.expert_used_count", 10)?;
    t.expert_feed_forward_length = required_u32(metadata, "qwen4exp.expert_feed_forward_length", 640)?;
    t.expert_shared_feed_forward_length = required_u32(metadata, "qwen4exp.expert_shared_feed_forward_length", 640)?;
    Ok(())
}

fn read_attention(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.attention_head_count = required_u32(metadata, "qwen4exp.attention.head_count", 24)?;
    t.attention_head_count_kv = required_u32(metadata, "qwen4exp.attention.head_count_kv", 2)?;
    t.attention_key_length = required_u32(metadata, "qwen4exp.attention.key_length", 256)?;
    t.attention_value_length = required_u32(metadata, "qwen4exp.attention.value_length", 256)?;
    t.rms_epsilon = required_float(metadata, "qwen4exp.attention.layer_norm_rms_epsilon")?;
    if (t.rms_epsilon - 1.0e-6).abs() > 1.0e-12 {
        return Err(BindingError::Metadata("qwen4exp.attention.layer_norm_rms_epsilon"));
    }
    Ok(())
}

fn read_rope(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.hc_count = required_u32(metadata, "qwen4exp.hyper_connection.count", 4)?;
    t.hc_low_rank = required_u32(metadata, "qwen4exp.hyper_connection.low_rank", 320)?;
    t.rope_dimension_count = required_u32(metadata, "qwen4exp.rope.dimension_count", 64)?;
    t.rope_dimension_sections = required_array(metadata, "qwen4exp.rope.dimension_sections", &[11, 11, 10, 0])?;
    t.rope_frequency_base = required_float(metadata, "qwen4exp.rope.freq_base")?;
    if t.rope_frequency_base != 10_000_000.0 {
        return Err(BindingError::Metadata("qwen4exp.rope.freq_base"));
    }
    Ok(())
}

fn read_indexer(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.indexer_head_count = required_u32(metadata, "qwen4exp.attention.indexer.head_count", 4)?;
    t.indexer_key_length = required_u32(metadata, "qwen4exp.attention.indexer.key_length", 128)?;
    t.indexer_top_k = required_u32(metadata, "qwen4exp.attention.indexer.top_k", 2048)?;
    Ok(())
}

fn read_ssm(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.ssm_conv_kernel = required_u32(metadata, "qwen4exp.ssm.conv_kernel", 4)?;
    t.ssm_state_size = required_u32(metadata, "qwen4exp.ssm.state_size", 128)?;
    t.ssm_group_count = required_u32(metadata, "qwen4exp.ssm.group_count", 16)?;
    t.ssm_time_step_rank = required_u32(metadata, "qwen4exp.ssm.time_step_rank", 48)?;
    t.ssm_inner_size = required_u32(metadata, "qwen4exp.ssm.inner_size", 6144)?;
    t.per_layer_embedding_length = required_u32(metadata, "qwen4exp.embedding_length_per_layer_input", 160)?;
    Ok(())
}

fn read_ple(t: &mut Qwen4ExpTopology, metadata: &MetadataSnapshot) -> Result<(), BindingError> {
    t.ple_layers = required_array(metadata, "qwen4exp.ple.layers", &[1])?;
    t.ple_ngram_size = required_u32(metadata, "qwen4exp.ple.ngram_size", 3)?;
    t.ple_heads_per_ngram = required_u32(metadata, "qwen4exp.ple.heads_per_ngram", 8)?;
    t.ple_conv_kernel = required_u32(metadata, "qwen4exp.ple.conv_kernel", 4)?;
    t.ple_eos_token_id = required_u32(metadata, "qwen4exp.ple.eos_token_id", 248_044)?;
    t.ple_image_token_id = required_u32(metadata, "qwen4exp.ple.image_token_id", 248_056)?;
    t.ple_head_offsets = required_array(metadata, "qwen4exp.ple.head_offsets", &PLE_HEAD_OFFSETS)?;
    t.ple_head_vocab_sizes = required_array(metadata, "qwen4exp.ple.head_vocab_sizes", &PLE_HEAD_VOCAB_SIZES)?;
    t.ple_layer_multipliers = required_array(metadata, "qwen4exp.ple.layer_multipliers", &PLE_LAYER_MULTIPLIERS)?;
    Ok(())
}

pub(super) fn validate_tokenizer(tokenizer: &TokenizerMetadata) -> Result<(), BindingError> {
    let id = |name: &str| tokenizer.special_ids.get(name).copied();
    if id("tokenizer.ggml.bos_token_id") != Some(248_044) {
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
