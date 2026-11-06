//! Moved out of the parent module by STRA-338: impl OriginalExpertStager.

#[allow(unused_imports)]
use super::stream_phases::{arm_scope, finish_scope, start_issuer};
use super::*;

impl<'ctx> OriginalExpertStager<'ctx> {
    /// Scope guarantees join/drain even on panic. No callback can extract the
    /// physical parent owner or issuer addresses; source-current/finite/actual
    /// runtime row checks remain mandatory at the caller's producer boundary.
    pub fn run_stream_all<'arena, 'loan, T>(
        &mut self,
        rows: OriginalPromptRows<'arena, 'loan, 'ctx>,
        copy: OriginalGpuStream<'ctx>,
        compute: OriginalGpuStream<'ctx>,
        first: u8,
        end: u8,
        options: OriginalStreamAllOptions,
        host_allowance: usize,
        consumer: impl FnOnce(&mut OriginalStreamAll<'_, 'arena, 'loan, 'ctx>) -> Result<T>,
    ) -> Result<(T, OriginalStreamAllCompleted<'arena, 'loan, 'ctx>)> {
        let ring = self.stream_preflight(&rows, (&copy, &compute), (first, end), options)?;
        self.check_stream_budget(options, host_allowance)?;
        let (mut entries, targets) = self.reserve_stream_targets(&rows, ring)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        let layer_start = self.queue_stream_jobs(&rows, (first, end), &mut entries)?;
        self.ensure_stream_events()?;
        let issuer = self.new_issuer(entries, targets, ring)?;
        let mut scope = OriginalStreamAll {
            stager: self,
            rows: Some(rows),
            copy: Some(copy),
            compute: Some(compute),
            issuer,
            thread: None,
            layer_start,
            first,
            end,
            next_layer: first,
            cursor: layer_start[first as usize],
            finished: false,
        };
        arm_scope(&mut scope, generation)?;
        if let Err(primary) = start_issuer(&mut scope, options, ring)? {
            return combine(Err(primary), scope.cleanup());
        }
        finish_scope(&mut scope, end, consumer)
    }
}
