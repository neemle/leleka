//! Moved out of the parent module by STRA-338: fn validate_owner_index_split, fn validate_owner_metadata_split, fn required_uint, fn required_u32, fn required_float, fn required_array ....

#[allow(unused_imports)]
use super::*;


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

pub(super) fn required_u32(
    metadata: &MetadataSnapshot,
    key: &'static str,
    expected: u32,
) -> Result<u32, BindingError> {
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

pub(super) fn topology(metadata: &MetadataSnapshot) -> Result<Qwen4ExpTopology, BindingError> {
    if metadata.architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    let block_count = required_u32(metadata, "qwen4exp.block_count", 48)?;
    let embedding_length = required_u32(metadata, "qwen4exp.embedding_length", 2560)?;
    let compression_ratios = required_array(
        metadata,
        "qwen4exp.attention.compress_ratios",
        &(0..48)
            .map(|layer| if layer % 4 == 3 { 4 } else { 0 })
            .collect::<Vec<_>>(),
    )?;
    let full_attention_interval = required_u32(metadata, "qwen4exp.full_attention_interval", 4)?;
    let expert_count = required_u32(metadata, "qwen4exp.expert_count", 512)?;
    let expert_used_count = required_u32(metadata, "qwen4exp.expert_used_count", 10)?;
    let expert_feed_forward_length =
        required_u32(metadata, "qwen4exp.expert_feed_forward_length", 640)?;
    let expert_shared_feed_forward_length =
        required_u32(metadata, "qwen4exp.expert_shared_feed_forward_length", 640)?;
    let attention_head_count = required_u32(metadata, "qwen4exp.attention.head_count", 24)?;
    let attention_head_count_kv = required_u32(metadata, "qwen4exp.attention.head_count_kv", 2)?;
    let attention_key_length = required_u32(metadata, "qwen4exp.attention.key_length", 256)?;
    let attention_value_length = required_u32(metadata, "qwen4exp.attention.value_length", 256)?;
    let rms_epsilon = required_float(metadata, "qwen4exp.attention.layer_norm_rms_epsilon")?;
    if (rms_epsilon - 1.0e-6).abs() > 1.0e-12 {
        return Err(BindingError::Metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
        ));
    }
    let hc_count = required_u32(metadata, "qwen4exp.hyper_connection.count", 4)?;
    let hc_low_rank = required_u32(metadata, "qwen4exp.hyper_connection.low_rank", 320)?;
    let rope_dimension_count = required_u32(metadata, "qwen4exp.rope.dimension_count", 64)?;
    let rope_dimension_sections = required_array(
        metadata,
        "qwen4exp.rope.dimension_sections",
        &[11, 11, 10, 0],
    )?;
    let rope_frequency_base = required_float(metadata, "qwen4exp.rope.freq_base")?;
    if rope_frequency_base != 10_000_000.0 {
        return Err(BindingError::Metadata("qwen4exp.rope.freq_base"));
    }
    let indexer_head_count = required_u32(metadata, "qwen4exp.attention.indexer.head_count", 4)?;
    let indexer_key_length = required_u32(metadata, "qwen4exp.attention.indexer.key_length", 128)?;
    let indexer_top_k = required_u32(metadata, "qwen4exp.attention.indexer.top_k", 2048)?;
    let ssm_conv_kernel = required_u32(metadata, "qwen4exp.ssm.conv_kernel", 4)?;
    let ssm_state_size = required_u32(metadata, "qwen4exp.ssm.state_size", 128)?;
    let ssm_group_count = required_u32(metadata, "qwen4exp.ssm.group_count", 16)?;
    let ssm_time_step_rank = required_u32(metadata, "qwen4exp.ssm.time_step_rank", 48)?;
    let ssm_inner_size = required_u32(metadata, "qwen4exp.ssm.inner_size", 6144)?;
    let per_layer_embedding_length =
        required_u32(metadata, "qwen4exp.embedding_length_per_layer_input", 160)?;
    let ple_layers = required_array(metadata, "qwen4exp.ple.layers", &[1])?;
    let ple_ngram_size = required_u32(metadata, "qwen4exp.ple.ngram_size", 3)?;
    let ple_heads_per_ngram = required_u32(metadata, "qwen4exp.ple.heads_per_ngram", 8)?;
    let ple_conv_kernel = required_u32(metadata, "qwen4exp.ple.conv_kernel", 4)?;
    let ple_eos_token_id = required_u32(metadata, "qwen4exp.ple.eos_token_id", 248_044)?;
    let ple_image_token_id = required_u32(metadata, "qwen4exp.ple.image_token_id", 248_056)?;
    let ple_head_offsets = required_array(
        metadata,
        "qwen4exp.ple.head_offsets",
        &[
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
        ],
    )?;
    let ple_head_vocab_sizes = required_array(
        metadata,
        "qwen4exp.ple.head_vocab_sizes",
        &[
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ],
    )?;
    let ple_layer_multipliers = required_array(
        metadata,
        "qwen4exp.ple.layer_multipliers",
        &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
    )?;
    let context_length = required_u32(metadata, "qwen4exp.context_length", 262_144)?;
    Ok(Qwen4ExpTopology {
        architecture: "qwen4exp".to_owned(),
        block_count,
        embedding_length,
        context_length,
        compression_ratios,
        full_attention_interval,
        expert_count,
        expert_used_count,
        expert_feed_forward_length,
        expert_shared_feed_forward_length,
        attention_head_count,
        attention_head_count_kv,
        attention_key_length,
        attention_value_length,
        rms_epsilon,
        hc_count,
        hc_low_rank,
        rope_dimension_count,
        rope_dimension_sections,
        rope_frequency_base,
        indexer_head_count,
        indexer_key_length,
        indexer_top_k,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_group_count,
        ssm_time_step_rank,
        ssm_inner_size,
        per_layer_embedding_length,
        ple_layers,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_conv_kernel,
        ple_eos_token_id,
        ple_image_token_id,
        ple_head_offsets,
        ple_head_vocab_sizes,
        ple_layer_multipliers,
    })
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
