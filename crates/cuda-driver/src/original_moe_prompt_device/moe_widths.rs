//! The widths and counts of one model's routed-expert layer, taken from its dims, and what is sized from them.

use crate::Dims;

/// The most routed experts the host route plan tracks (its bitsets are eight 64-bit words).
pub(super) const MAX_EXPERTS: usize = 512;

/// Widths in values; byte sizes are these times the element size of the span (4 for F32, 2 for F16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MoeWidths {
    /// Hidden width.
    pub(super) n: usize,
    /// Routed experts to choose among.
    pub(super) experts: usize,
    /// Routed experts each token uses.
    pub(super) used: usize,
    /// Shared-expert feed-forward width.
    pub(super) shared_ff: usize,
}

impl MoeWidths {
    pub(super) const fn of(dims: Dims) -> Self {
        Self { n: dims.n, experts: dims.experts, used: dims.experts_used, shared_ff: dims.shared_ff }
    }
    /// The F16 scratch one shared matrix is dequantized into: the largest of gate, up and down.
    pub(super) const fn scratch_bytes(&self) -> usize {
        self.n * self.shared_ff * 2
    }
    /// `(outputs, depth)` of the shared gate, up and down matrices.
    pub(super) const fn shared_matrices(&self) -> [(usize, usize); 3] {
        [(self.shared_ff, self.n), (self.shared_ff, self.n), (self.n, self.shared_ff)]
    }
    /// Bytes of the routed ids (or weights) of `t` rows.
    pub(super) const fn route_bytes(&self, t: usize) -> usize {
        t * self.used * 4
    }
    /// A model whose expert count the host route plan cannot track is refused.
    pub(super) const fn is_trackable(&self) -> bool {
        self.experts <= MAX_EXPERTS && self.used <= self.experts && self.used > 0
    }
}

#[cfg(test)]
mod tests;
