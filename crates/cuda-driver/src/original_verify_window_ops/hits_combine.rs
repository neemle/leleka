//! D2 `LELEKA_SM120_HITS_IN_COMBINE`: `add_hits` folded into the combine kernel (upstream `combine_k10_vec4_hits`,
//! `native_moe_combine_multi_hits_added`), one launch less per layer.
//!
//! Scaffold only (claude/ffn-scaffold). With the switch on, `hit_add` records nothing and `combine` calls
//! `ffn_hits_combine` for every combine, batched or not, so the method must add the CPU hit rows in all cases.

#[allow(unused_imports)]
use super::*;

impl OriginalVerifyWindowOps<'_, '_, '_> {
    /// The combine of a layer with the CPU hit rows added inside it (replaces `hit_add` + `combine`).
    pub(super) fn ffn_hits_combine(&mut self, _rows: Rows, _batched: bool) -> Result<()> {
        Err(Error::UnsupportedQwenOperation)
    }
}
