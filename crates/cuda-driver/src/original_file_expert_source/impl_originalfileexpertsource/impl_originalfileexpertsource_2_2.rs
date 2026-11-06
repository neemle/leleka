//! Moved out of the parent module by STRA-338: impl OriginalFileExpertSource (2).

#[allow(unused_imports)]
use super::build_phases::{discard_arena, poison_parts};
use super::*;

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
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut arena = match api.allocate(layout.bytes, options.pin) {
            Ok(a) => a,
            Err(primary) => {
                let pop = guard.finish();
                if matches!(primary, Error::Driver { .. }) || pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                return combine(Err(primary), pop);
            }
        };
        let prepare = self.fill_arena(api, &mut arena, &layout, options, stack);
        let pop = guard.finish();
        if pop.is_err() {
            poison_parts(&mut self.failed, self.context);
            std::mem::forget(arena);
            return combine(prepare, pop);
        }
        if let Err(primary) = prepare {
            return discard_arena(&mut self.failed, self.context, api, arena, primary);
        }
        self.arena = Some(arena);
        self.offsets = layout.offsets;
        self.ready = true;
        self.lent_slots = if layout.lend.is_some() { cache.slots() - layout.keep_from } else { 0 };
        Ok(())
    }
}
