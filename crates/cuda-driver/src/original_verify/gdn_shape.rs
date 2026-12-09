//! Sizes of the recurrent (GDN) layers of one model shape: the canonical state image, the weight operands and the
//! launch grids of the verifier's convolution, gate and recurrence kernels. Those kernels take the widths as arguments;
//! only the state width of a head and the convolution length are compiled in.

use super::OriginalVerifyGeometry;
use leleka_model_profile::Dims;

/// State width of one value head (`S` of the kernels).
const STATE: usize = 128;
/// Convolution inputs kept per channel between windows.
const CONV_HISTORY: usize = 3;

/// The recurrent layers of one model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalGdnShape {
    pub layers: usize,
    pub n: usize,
    pub channels: usize,
    pub value_heads: usize,
    pub key_heads: usize,
}

impl OriginalGdnShape {
    pub const fn of(d: Dims) -> Self {
        Self {
            layers: d.gdn_layers(),
            n: d.n,
            channels: d.conv_channels(),
            value_heads: d.value_heads,
            key_heads: d.key_heads,
        }
    }
    pub(crate) const fn of_geometry(g: &OriginalVerifyGeometry) -> Self {
        let layers = g.gdn_layers();
        Self { layers, n: g.n, channels: g.channels, value_heads: g.value_heads, key_heads: g.key_heads }
    }
    /// Floats of one layer's recurrent state.
    pub const fn state_words(self) -> usize {
        STATE * self.value_heads * STATE
    }
    /// Floats of one layer's convolution history.
    pub const fn history_words(self) -> usize {
        self.channels * CONV_HISTORY
    }
    pub const fn layer_bytes(self) -> usize {
        (self.state_words() + self.history_words()) * 4
    }
    /// The canonical image of all recurrent layers.
    pub const fn canonical_bytes(self) -> usize {
        self.layers * self.layer_bytes()
    }
    /// Floats of one row of the recurrence output.
    pub const fn value_width(self) -> usize {
        self.value_heads * STATE
    }
    /// Bytes of the convolution, alpha, beta, `dt`, `a` and norm operands of one layer, in this order.
    pub const fn weight_bytes(self) -> [usize; 6] {
        let gates = self.value_heads * self.n * 2;
        let heads = self.value_heads * 4;
        [self.channels * 4 * 4, gates, gates, heads, heads, STATE * 4]
    }
    /// Blocks of the convolution: 128 channels a block.
    pub(crate) const fn conv_blocks(self) -> u32 {
        (self.channels / 128) as u32
    }
    /// Blocks of the convolution history commit: 256 channels a block.
    pub(crate) const fn commit_blocks(self) -> u32 {
        (self.channels / 256) as u32
    }
    /// Blocks of the alpha/beta projection: eight of its `2 * value_heads` rows a block.
    pub(crate) const fn gate_blocks(self) -> u32 {
        (2 * self.value_heads).div_ceil(8) as u32
    }
    /// Grid of the fused commit: per layer one block a value head and one per 512 convolution channels.
    pub(crate) const fn fused_commit_grid(self) -> [u32; 3] {
        [(self.value_heads + self.channels / 512) as u32, self.layers as u32, 1]
    }
}
