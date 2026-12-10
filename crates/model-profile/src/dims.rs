//! The widths and counts the host sizes its buffers and launch grids from: one value per model shape, taken from the
//! shape the profile states.

use crate::geometry::Geometry;

/// A [`Geometry`] in the host's index type, with the derived widths the kernels were compiled with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Hidden width.
    pub n: usize,
    /// Hyper-connection streams per layer.
    pub hc: usize,
    /// Low rank of the hyper-connection read.
    pub hc_lr: usize,
    /// Trunk layers.
    pub layers: usize,
    /// Every `full_interval`-th layer is a sparse attention layer, the others are linear (GDN) layers.
    pub full_interval: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub ff: usize,
    pub shared_ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_block: usize,
    pub index_top_k: usize,
    pub state_size: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub ple_width: usize,
    pub vocabulary: usize,
}

impl Geometry {
    pub const fn dims(&self) -> Dims {
        Dims {
            n: self.embedding_length as usize,
            hc: self.hc_count as usize,
            hc_lr: self.hc_low_rank as usize,
            layers: self.trunk_layers as usize,
            full_interval: self.full_attention_interval as usize,
            experts: self.expert_count as usize,
            experts_used: self.experts_used as usize,
            ff: self.expert_feed_forward as usize,
            shared_ff: self.shared_feed_forward as usize,
            heads: self.attention_heads as usize,
            kv_heads: self.attention_kv_heads as usize,
            head_dim: self.attention_head_dim as usize,
            index_heads: self.indexer_heads as usize,
            index_dim: self.indexer_key_length as usize,
            index_block: self.indexer_block as usize,
            index_top_k: self.indexer_top_k as usize,
            state_size: self.ssm_state_size as usize,
            key_heads: self.ssm_group_count as usize,
            value_heads: self.ssm_value_heads as usize,
            ple_width: self.ple_row_width as usize,
            vocabulary: self.vocab_size as usize,
        }
    }
}

impl Dims {
    /// Width of one layer's hyper-connection residual.
    pub const fn hc_width(&self) -> usize {
        self.hc * self.n
    }
    /// Values of the input stage's convolution history: nine hyper-connection residuals.
    pub const fn ple_history(&self) -> usize {
        9 * self.hc_width()
    }
    pub const fn qsa_layers(&self) -> usize {
        self.layers / self.full_interval
    }
    pub const fn gdn_layers(&self) -> usize {
        self.layers - self.qsa_layers()
    }
    /// Width of the GDN value state (and of the attention output of a GDN layer).
    pub const fn value_width(&self) -> usize {
        self.value_heads * self.state_size
    }
    /// Channels of the GDN input convolution: queries, keys and values.
    pub const fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.state_size + self.value_width()
    }
    /// Cells one sparse attention step selects: the indexer's top-k plus the unfinished block.
    pub const fn selection(&self) -> usize {
        self.index_top_k + self.index_block - 1
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel_set::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn derived_widths_are_those_the_kernels_were_compiled_with() {
        let flash = FLASH_NEXT.geometry.dims();
        assert_eq!((flash.n, flash.hc_width(), flash.hc_lr, flash.conv_channels()), (2560, 10_240, 320, 10_240));
        assert_eq!((flash.value_width(), flash.gdn_layers(), flash.qsa_layers()), (6144, 36, 12));
        assert_eq!((flash.experts, flash.experts_used, flash.ff, flash.heads), (512, 10, 640, 24));
        assert_eq!(flash.selection(), 2051);
        assert_eq!(flash.ple_history(), 92_160);
        let q4 = QWEN4_35B.geometry.dims();
        assert_eq!((q4.n, q4.hc_width(), q4.hc_lr, q4.conv_channels()), (2048, 8192, 256, 8192));
        assert_eq!((q4.value_width(), q4.gdn_layers(), q4.qsa_layers()), (4096, 30, 10));
        assert_eq!((q4.experts, q4.experts_used, q4.ff, q4.heads, q4.ple_width), (256, 8, 512, 16, 128));
    }
}
