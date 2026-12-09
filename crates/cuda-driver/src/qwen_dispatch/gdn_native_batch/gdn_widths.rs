//! The widths of one model's GDN layer, taken from its dims, and what the prompt device sizes from them.

use crate::Dims;

/// Widths in values; byte sizes are these times the element size of the span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnWidths {
    /// Hidden width.
    pub(crate) n: usize,
    /// Value heads; also the width of the gate, beta and the alpha and beta projections.
    pub(crate) heads: usize,
    /// State size: the width of one key or value head.
    pub(crate) state: usize,
    /// Channels of the input convolution: queries, keys and values.
    pub(crate) conv: usize,
    /// Width of the value state and of the layer's attention output: `heads * state`.
    pub(crate) value: usize,
    /// Key heads, each normalised separately.
    pub(crate) key_heads: usize,
}

impl GdnWidths {
    pub(crate) const fn of(dims: Dims) -> Self {
        Self {
            n: dims.n,
            heads: dims.value_heads,
            state: dims.state_size,
            conv: dims.conv_channels(),
            value: dims.value_width(),
            key_heads: dims.key_heads,
        }
    }
    /// Values of the convolution history: three previous columns of every channel.
    pub(crate) const fn history_words(&self) -> usize {
        self.conv * 3
    }
    /// Values of the recurrent state: a `state x state` matrix for every value head.
    pub(crate) const fn state_words(&self) -> usize {
        self.state * self.heads * self.state
    }
    /// The F16 scratch one projection matrix is dequantized into: the widest of QKV, Z and Out.
    pub(crate) const fn scratch_bytes(&self) -> usize {
        let widest = if self.conv > self.value { self.conv } else { self.value };
        widest * self.n * 2
    }
    /// Tiles of 256 channels the fused tiled convolution walks.
    pub(crate) const fn conv_tiles(&self) -> usize {
        self.conv / 256
    }
    /// Blocks of 128 channels the convolution kernels launch.
    pub(crate) const fn conv_blocks(&self) -> usize {
        self.conv / 128
    }
    /// Width of a row of the alpha and beta projections together.
    pub(crate) const fn ab_width(&self) -> usize {
        2 * self.heads
    }
    /// Query and key heads the L2 normalisation walks.
    pub(crate) const fn l2_heads(&self) -> usize {
        2 * self.key_heads
    }
    /// Blocks of the token-serial recurrence over the value heads.
    pub(crate) const fn recurrence_blocks(&self) -> usize {
        self.heads * 4
    }
    /// Blocks of the key-head variant of the recurrence.
    pub(crate) const fn recurrence_key_blocks(&self) -> usize {
        self.key_heads * 4
    }
}

#[cfg(test)]
mod tests;
