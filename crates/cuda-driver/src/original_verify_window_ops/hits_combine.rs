//! D2 `LELEKA_SM120_HITS_IN_COMBINE`: `add_hits` folded into the combine kernel (upstream `combine_k10_vec4_hits`,
//! `native_moe_combine_multi_hits_added`), one launch less per layer.
//!
//! With the switch on, `hit_add` records nothing and `combine` calls `ffn_hits_combine` for every combine, batched or
//! not. The method records ONE `leleka_verify_combine_k10_vec4_hits` launch over all rows of the group
//! (`plan_hits_combine.rs`): it adds the CPU hit rows listed in the plan (`part + hit`, as `add_hits_kernel` does) and
//! then computes the combine with the arithmetic of `sm120_combine_vec4`, which is the arithmetic of the scalar
//! `mtp_full_combine`. So the switch covers the plain combine and the `LELEKA_SM120_COMBINE_VEC4` combine alike, and
//! it needs no other switch. When the shape does not fit the vector kernel (k != 10, `n_embd % 4 != 0`, an unaligned
//! row, the legacy double-precision combine) the method records the two launches it replaces, `add_hits` then the
//! combine the planner would have chosen, so the hit rows are added in every case.
#[path = "hits_combine/plan_hits_combine.rs"]
mod plan_hits_combine;

use super::{AssetSpec, Launch, OriginalVerifyWindowOps, Planner, Result, Rows, ffn};
#[cfg(test)]
use super::{A, Error};
pub(crate) use plan_hits_combine::HITS_COMBINE;
#[cfg(test)]
use plan_hits_combine::E_COMBINE_HITS;
use plan_hits_combine::{HitsCombineSite, plan_hits_combine};

/// The assets the window preloads before capture for the FFN switches: the folded combine when it is on.
pub(super) fn assets(ffn: ffn::FfnSwitches) -> Vec<&'static AssetSpec> {
    if ffn.hits_in_combine { vec![&HITS_COMBINE] } else { Vec::new() }
}

impl OriginalVerifyWindowOps<'_, '_, '_> {
    /// The combine of a layer with the CPU hit rows added inside it (replaces `hit_add` + `combine`).
    pub(super) fn ffn_hits_combine(&mut self, rows: Rows, batched: bool) -> Result<()> {
        match self.folded_combine(rows)? {
            Some(launch) => self.launch(vec![launch]),
            None => {
                self.plan_launch(|p| p.hit_add(rows))?;
                self.plan_launch(|p| p.combine(rows, batched))
            }
        }
    }

    /// The single folded launch of `rows`, or `None` when the shape needs the two scalar launches.
    fn folded_combine(&self, rows: Rows) -> Result<Option<Launch>> {
        let layout = self.plan();
        let site = HitsCombineSite {
            rows,
            native_combine: Planner::moe_knobs_of(&self.policy).native_combine,
            hit_rows: self.plan_word(rows.group, layout.dst)?,
            hit_count: self.plan_word(rows.group, layout.counts + 1)?,
        };
        plan_hits_combine(self.journal(), &self.geometry(), site)
    }
}

#[cfg(test)]
#[path = "hits_combine/tests.rs"]
mod tests;
