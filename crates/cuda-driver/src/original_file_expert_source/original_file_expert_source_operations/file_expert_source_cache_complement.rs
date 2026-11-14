//! Builds the cache complement: after the primary cache is complete and fenced, plans and fills one host arena
//! (pinned if asked) with every expert the cache does not hold, cleaning up or leaking the arena by failure kind.

use super::build_phases::{ArenaFillPlan, alloc_failed, discard_arena, leak_arena, poison_parts};
use super::{Error, OriginalExpertCache, OriginalFileExpertSource, OriginalResidentOptions, Result, combine};

impl<'ctx> OriginalFileExpertSource<'ctx> {
    /// Genuine original primary cache membership, complete fill and Context fence,
    /// not caller-provided booleans. Additional/rank lists retain Original validation.
    pub fn build_cache_complement(
        &mut self,
        cache: &OriginalExpertCache<'ctx>,
        options: OriginalResidentOptions,
        additional: &[(i32, i32)],
        rank: Option<&[(i32, i32)]>,
    ) -> Result<()> {
        self.build_preflight(cache)?;
        let (primary, slot_bytes) = self.collect_primary(cache)?;
        let layout = self.plan_layout(cache, (&primary, &slot_bytes), (additional, rank), options)?;
        let stack = self.check_host_budget(&layout, (&primary, &slot_bytes), options.headroom_bytes)?;
        let guard = self.context.enter().inspect_err(|_| poison_parts(&mut self.failed, self.context))?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut arena = match api.allocate(layout.bytes, options.pin) {
            Ok(a) => a,
            Err(primary) => return alloc_failed(&mut self.failed, self.context, guard, primary),
        };
        let prepare = self.fill_arena(api, &mut arena, ArenaFillPlan { layout: &layout, options, stack });
        let pop = guard.finish();
        if pop.is_err() {
            return leak_arena(&mut self.failed, self.context, arena, combine(prepare, pop));
        }
        if let Err(primary) = prepare {
            return discard_arena(&mut self.failed, self.context, api, arena, primary);
        }
        self.commit_arena(arena, layout, cache.slots());
        Ok(())
    }
}
