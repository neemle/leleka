//! The widths and counts of one model's routed-expert layer, taken from the dims the model was bound under.

use leleka_cuda_driver::Dims;

/// Trunk layers, hidden width, expert feed-forward width, experts to choose among and experts each token uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoutedShape {
    pub(crate) layers: usize,
    pub(crate) n: usize,
    pub(crate) ff: usize,
    pub(crate) experts: usize,
    pub(crate) selected: usize,
}

impl RoutedShape {
    pub(crate) const fn of(dims: Dims) -> Self {
        Self { layers: dims.layers, n: dims.n, ff: dims.ff, experts: dims.experts, selected: dims.experts_used }
    }
    /// Bytes the file holds for the shared gate scalar row: BF16 (kind 30) or F32 (kind 0) of `n` values. The scalar is
    /// always delivered as BF16, so an F32 row must narrow exactly (`moe_route::narrow_exactly`).
    pub(crate) fn gate_scalar_file_bytes(&self, kind: u32, dimensions: &[u64], byte_length: u64) -> Option<usize> {
        let bytes = self.n
            * match kind {
                30 => 2,
                0 => 4,
                _ => return None,
            };
        (dimensions == [self.n as u64] && byte_length == bytes as u64).then_some(bytes)
    }
    /// Entries of a per-(layer, expert) table, laid out `layer * experts + expert`.
    pub(crate) const fn table_len(&self) -> usize {
        self.layers * self.experts
    }
    /// The slot of `(layer, expert)` in a per-(layer, expert) table, or `None` outside the model.
    pub(crate) const fn slot(&self, layer: u32, expert: u32) -> Option<usize> {
        if layer as usize >= self.layers || expert as usize >= self.experts {
            return None;
        }
        Some(layer as usize * self.experts + expert as usize)
    }
    /// `(columns, rows)` of a gate or up matrix (`down` false) or of the down matrix (`down` true).
    pub(crate) const fn matrix(&self, down: bool) -> (usize, usize) {
        if down { (self.ff, self.n) } else { (self.n, self.ff) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_cuda_driver::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn each_model_states_its_own_routed_layer() {
        let flash = RoutedShape::of(FLASH_NEXT.geometry.dims());
        assert_eq!((flash.n, flash.ff, flash.experts, flash.selected), (2560, 640, 512, 10));
        assert_eq!((flash.matrix(false), flash.matrix(true)), ((2560, 640), (640, 2560)));
        assert_eq!((flash.layers, flash.table_len()), (48, 48 * 512));
        let slots = (flash.slot(0, 0), flash.slot(47, 511), flash.slot(48, 0), flash.slot(0, 512));
        assert_eq!(slots, (Some(0), Some(24575), None, None));
        let q4 = RoutedShape::of(QWEN4_35B.geometry.dims());
        assert_eq!((q4.n, q4.ff, q4.experts, q4.selected), (2048, 512, 256, 8));
        assert_eq!((q4.matrix(false), q4.matrix(true)), ((2048, 512), (512, 2048)));
        assert_eq!((q4.layers, q4.table_len()), (40, 40 * 256));
        assert_eq!((q4.slot(39, 255), q4.slot(40, 0), q4.slot(0, 256)), (Some(10239), None, None));
    }
}
