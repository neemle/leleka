//! The accessors of `Qwen4ExpTopology` and `ResolvedTensor` (architecture, RMS epsilon, RoPE, compression ratios, PLE
//! layers) and the text of `BindingError`.
//! Apart from `expected_inventory` and the validators, which check a model against it.

use super::{BindingError, Error, Qwen4ExpTopology, ResolvedTensor, fmt};

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identity(shard) => write!(f, "artifact identity rejected for shard {shard}"),
            Self::Split(field) => write!(f, "split metadata rejected: {field}"),
            Self::Metadata(field) => write!(f, "model metadata rejected: {field}"),
            Self::Tokenizer(field) => write!(f, "tokenizer metadata rejected: {field}"),
            Self::Role(role) => write!(f, "tensor role rejected: {role}"),
            Self::Geometry(role) => write!(f, "tensor geometry rejected: {role}"),
            Self::Range(role) => write!(f, "tensor range rejected: {role}"),
            Self::Io(_) => f.write_str("GGUF stream I/O failed"),
        }
    }
}

impl Error for BindingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl Qwen4ExpTopology {
    pub fn architecture(&self) -> &str {
        &self.architecture
    }
    pub fn rms_epsilon(&self) -> f64 {
        self.rms_epsilon
    }
    pub fn rope_frequency_base(&self) -> f64 {
        self.rope_frequency_base
    }
    pub fn compression_ratios(&self) -> &[u64] {
        &self.compression_ratios
    }
    pub fn rope_dimension_sections(&self) -> &[u64] {
        &self.rope_dimension_sections
    }
    pub fn ple_layers(&self) -> &[u64] {
        &self.ple_layers
    }
    pub fn ple_head_offsets(&self) -> &[u64] {
        &self.ple_head_offsets
    }
    pub fn ple_head_vocab_sizes(&self) -> &[u64] {
        &self.ple_head_vocab_sizes
    }
    pub fn ple_layer_multipliers(&self) -> &[u64] {
        &self.ple_layer_multipliers
    }
    topology_u32_accessors!(
        block_count => block_count,
        embedding_length => embedding_length,
        context_length => context_length,
        full_attention_interval => full_attention_interval,
        expert_count => expert_count,
        expert_used_count => expert_used_count,
        expert_feed_forward_length => expert_feed_forward_length,
        expert_shared_feed_forward_length => expert_shared_feed_forward_length,
        attention_head_count => attention_head_count,
        attention_head_count_kv => attention_head_count_kv,
        attention_key_length => attention_key_length,
        attention_value_length => attention_value_length,
        hc_count => hc_count,
        hc_low_rank => hc_low_rank,
        rope_dimension_count => rope_dimension_count,
        indexer_head_count => indexer_head_count,
        indexer_key_length => indexer_key_length,
        indexer_top_k => indexer_top_k,
        ssm_conv_kernel => ssm_conv_kernel,
        ssm_state_size => ssm_state_size,
        ssm_group_count => ssm_group_count,
        ssm_time_step_rank => ssm_time_step_rank,
        ssm_inner_size => ssm_inner_size,
        per_layer_embedding_length => per_layer_embedding_length,
        ple_ngram_size => ple_ngram_size,
        ple_heads_per_ngram => ple_heads_per_ngram,
        ple_conv_kernel => ple_conv_kernel,
        ple_eos_token_id => ple_eos_token_id,
        ple_image_token_id => ple_image_token_id,
    );
}

impl ResolvedTensor {
    pub fn shard(&self) -> u8 {
        self.shard
    }
    pub fn tensor_number(&self) -> usize {
        self.tensor_number
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn kind(&self) -> u32 {
        self.kind
    }
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }
    pub fn absolute_start(&self) -> u64 {
        self.absolute_start
    }
    pub fn byte_length(&self) -> u64 {
        self.byte_length
    }
}
