//! The retained index image of a layer as the fused indexer launch binds it (`LELEKA_SM120_FUSED_QSA_PRELUDE`).

use super::original_verify_qsa_journal::image_addresses;
use super::{
    Error, OriginalVerifyGdnJournal, OriginalVerifyQsaJournal, OriginalVerifyRope, POSITION_ROW_BYTES, Result, whole,
};
use crate::original_verify::qsa::fused_prelude::{IndexImage, IndexRope};

impl<'ctx> OriginalVerifyQsaJournal<'ctx> {
    /// The addresses and RoPE constants every row append of `layer` binds (`append_plan` / `append_args`), or `None`
    /// with retained angle tables: only the analytic variant (`verify_qsa_append_analytic`) is fused.
    pub(crate) fn index_image(
        &self,
        journal: &OriginalVerifyGdnJournal<'ctx>,
        layer: usize,
    ) -> Result<Option<IndexImage>> {
        self.validate_context(journal.context())?;
        if layer >= 12 {
            return Err(Error::InvalidQwenShape);
        }
        if self.rope.angles.is_some() {
            return Ok(None);
        }
        let i = self.index(layer)?;
        let [tail, dead, pooled, block_pos] = image_addresses(&i)?;
        let gamma = whole(self.context, &self.gamma[layer], 512)?;
        let positions = self
            .rope
            .positions
            .as_ref()
            .map(|b| whole(self.context, b, self.context.serving_geometry().cells() * POSITION_ROW_BYTES))
            .transpose()?
            .unwrap_or(0);
        Ok(Some(IndexImage { tail, dead, pooled, block_pos, gamma, positions, rope: index_rope(&self.rope) }))
    }
}

/// The analytic RoPE constants every row append binds.
fn index_rope(r: &OriginalVerifyRope<'_>) -> IndexRope {
    IndexRope {
        theta_scale: r.theta_scale,
        freq_scale: r.freq_scale,
        corr_low: r.corr_low,
        corr_high: r.corr_high,
        ext_factor: r.ext_factor,
        magnitude: r.magnitude,
    }
}
