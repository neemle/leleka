//! The shape of one model of the qwen4exp family, and the widths derived from it.

use serde::Deserialize;
use std::fmt;

macro_rules! geometry {
    ($($field:ident => $key:literal),+ $(,)?) => {
        /// The independent dimensions; every field is named by the GGUF metadata key it must equal (after the
        /// `qwen4exp.` prefix), except `trunk_layers` and `vocab_size`, which a file states otherwise.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct Geometry {
            $(pub $field: u32,)+
        }

        impl Geometry {
            fn entries(&self) -> Vec<(&'static str, u32)> {
                vec![$(($key, self.$field)),+]
            }
        }
    };
}

geometry! {
    trunk_layers => "trunk_layers",
    mtp_layers => "nextn_predict_layers",
    full_attention_interval => "full_attention_interval",
    embedding_length => "embedding_length",
    vocab_size => "vocab_size",
    context_length => "context_length",
    attention_heads => "attention.head_count",
    attention_kv_heads => "attention.head_count_kv",
    attention_head_dim => "attention.key_length",
    rope_dimensions => "rope.dimension_count",
    indexer_heads => "attention.indexer.head_count",
    indexer_key_length => "attention.indexer.key_length",
    indexer_top_k => "attention.indexer.top_k",
    indexer_block => "attention.compress_ratios",
    expert_count => "expert_count",
    experts_used => "expert_used_count",
    expert_feed_forward => "expert_feed_forward_length",
    shared_feed_forward => "expert_shared_feed_forward_length",
    hc_count => "hyper_connection.count",
    hc_low_rank => "hyper_connection.low_rank",
    ssm_state_size => "ssm.state_size",
    ssm_group_count => "ssm.group_count",
    ssm_value_heads => "ssm.time_step_rank",
    ssm_conv_kernel => "ssm.conv_kernel",
    ple_row_width => "embedding_length_per_layer_input",
}

/// The first dimension in which two shapes differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeMismatch {
    pub key: &'static str,
    pub found: u32,
    pub expected: u32,
}

impl fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}={}, expected {}", self.key, self.found, self.expected)
    }
}

impl Geometry {
    pub fn mismatch(&self, expected: &Self) -> Option<ShapeMismatch> {
        self.entries()
            .into_iter()
            .zip(expected.entries())
            .find(|(found, wanted)| found.1 != wanted.1)
            .map(|((key, found), (_, expected))| ShapeMismatch { key, found, expected })
    }

    pub fn value_of(&self, key: &str) -> Option<u64> {
        self.entries().into_iter().find(|entry| entry.0 == key).map(|entry| u64::from(entry.1))
    }

    /// How many dimensions a file's metadata states with this shape's value.
    pub fn matching_keys(&self, lookup: impl Fn(&str) -> Option<u64>) -> usize {
        self.entries().into_iter().filter(|(key, value)| lookup(key) == Some(u64::from(*value))).count()
    }

    /// `block_count` of a model file: the trunk and the MTP blocks stored after it.
    pub const fn file_blocks(&self) -> u32 {
        self.trunk_layers + self.mtp_layers
    }
    pub const fn is_full_attention(&self, layer: u32) -> bool {
        layer % self.full_attention_interval == self.full_attention_interval - 1
    }
    pub const fn full_attention_layers(&self) -> u32 {
        self.trunk_layers / self.full_attention_interval
    }
    pub const fn linear_attention_layers(&self) -> u32 {
        self.trunk_layers - self.full_attention_layers()
    }
    pub const fn hc_width(&self) -> u32 {
        self.hc_count * self.embedding_length
    }
    pub const fn ssm_value_width(&self) -> u32 {
        self.ssm_state_size * self.ssm_value_heads
    }
    pub const fn ssm_conv_channels(&self) -> u32 {
        2 * self.ssm_state_size * self.ssm_group_count + self.ssm_value_width()
    }
    /// `attn_q` holds the queries and the output gate.
    pub const fn attention_q_width(&self) -> u32 {
        2 * self.attention_output_width()
    }
    pub const fn attention_output_width(&self) -> u32 {
        self.attention_heads * self.attention_head_dim
    }
    pub const fn attention_kv_width(&self) -> u32 {
        self.attention_kv_heads * self.attention_head_dim
    }
    pub const fn indexer_query_width(&self) -> u32 {
        self.indexer_heads * self.indexer_key_length
    }
}
