//! The layer counts a verifier binding must hold: one entry per linear (GDN) layer and per sparse attention (QSA)
//! layer of the model the window is laid out for.

use super::OriginalVerifyGeometry;
use crate::{Error, Result};

impl OriginalVerifyGeometry {
    /// A binding of per-layer entries holds exactly `gdn` linear and `qsa` sparse attention entries of this model.
    pub(crate) fn require_layer_counts(&self, gdn: usize, qsa: usize) -> Result<()> {
        if gdn != self.gdn_layers() || qsa != self.qsa_layers() {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::original_verify::OriginalVerifyExtent;
    use leleka_model_profile::{FLASH_NEXT, KERNEL_SETS, QWEN4_35B};

    fn geometry_of(set: &leleka_model_profile::KernelSet) -> OriginalVerifyGeometry {
        let staging_blobs = OriginalVerifyExtent::staging_blobs_of(set, 8);
        let extent = OriginalVerifyExtent { max_t: 8, max_cells: 4096, max_expert_blob: 1 << 21, staging_blobs };
        OriginalVerifyGeometry::of_model(set.geometry.dims(), extent)
    }

    #[test]
    fn flash_next_binds_thirty_six_linear_and_twelve_sparse_layers() {
        let g = geometry_of(&FLASH_NEXT);
        assert_eq!((g.layers, g.gdn_layers(), g.qsa_layers()), (48, 36, 12));
        assert!(g.require_layer_counts(36, 12).is_ok());
        assert!(g.require_layer_counts(30, 10).is_err());
        assert!(g.require_layer_counts(36, 10).is_err());
        assert!(g.require_layer_counts(30, 12).is_err());
    }

    #[test]
    fn qwen4_binds_thirty_linear_and_ten_sparse_layers() {
        let g = geometry_of(&QWEN4_35B);
        assert_eq!((g.layers, g.gdn_layers(), g.qsa_layers()), (40, 30, 10));
        assert!(g.require_layer_counts(30, 10).is_ok());
        assert!(g.require_layer_counts(36, 12).is_err());
        assert!(g.require_layer_counts(0, 0).is_err());
    }

    #[test]
    fn the_counts_follow_the_profile_of_every_kernel_set() {
        for set in KERNEL_SETS {
            let (g, d) = (geometry_of(set), set.geometry.dims());
            assert!(g.require_layer_counts(d.gdn_layers(), d.qsa_layers()).is_ok(), "{}", set.id);
            assert_eq!(g.gdn_layers() + g.qsa_layers(), d.layers, "{}", set.id);
        }
    }
}
