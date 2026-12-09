//! run_stream_all: opens one all-expert stream scope over the prompt rows (preflight, budget, targets, queued jobs,
//! issuer), runs the consumer inside it and finishes the scope, which guarantees join and drain even on panic.

use super::stream_phases::{arm_scope, finish_scope, open_scope, start_or_cleanup};
use super::{
    Error, OriginalExpertStager, OriginalPromptRows, OriginalStreamAll, OriginalStreamAllCompleted,
    OriginalStreamAllPass, OriginalStreamPair, Result,
};

impl<'ctx> OriginalExpertStager<'ctx> {
    /// Scope guarantees join/drain even on panic. No callback can extract the
    /// physical parent owner or issuer addresses; source-current/finite/actual
    /// runtime row checks remain mandatory at the caller's producer boundary.
    pub fn run_stream_all<'arena, 'loan, T>(
        &mut self,
        rows: OriginalPromptRows<'arena, 'loan, 'ctx>,
        streams: OriginalStreamPair<'ctx>,
        pass: OriginalStreamAllPass,
        consumer: impl FnOnce(&mut OriginalStreamAll<'_, 'arena, 'loan, 'ctx>) -> Result<T>,
    ) -> Result<(T, OriginalStreamAllCompleted<'arena, 'loan, 'ctx>)> {
        let OriginalStreamPair { copy, compute } = streams;
        let OriginalStreamAllPass { first, end, options, host_allowance } = pass;
        let ring = self.stream_preflight(&rows, (&copy, &compute), (first, end), options)?;
        self.check_stream_budget(options, host_allowance)?;
        let (mut entries, targets) = self.reserve_stream_targets(&rows, ring)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        let (layer_start, experts) = self.queue_stream_jobs(&rows, (first, end), &mut entries)?;
        self.ensure_stream_events()?;
        let issuer = self.new_issuer(entries, targets, ring)?;
        let streams = (rows, copy, compute);
        let mut scope = open_scope(self, streams, (issuer, layer_start, experts), (first, end));
        arm_scope(&mut scope, generation)?;
        start_or_cleanup(&mut scope, options, ring)?;
        finish_scope(&mut scope, end, consumer)
    }
}
