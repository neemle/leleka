//! Prefix cache metrics of OriginalServeStack, retirement of kept decode graphs, closing of every owner in dependency
//! order (the first failure is reported after all were attempted) and marking the stack broken.

use super::{Error, ModelBinding, OriginalServeStack, Result, retire_kept};

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// The prefix cache's metrics line (`None` when the cache is off).
    #[allow(dead_code)]
    pub(crate) fn prefix_metrics(&self) -> Option<String> {
        self.prefix.as_ref().map(|prefix| prefix.describe())
    }

    /// Bytes the prefix cache holds now (0 when it is off).
    #[allow(dead_code)]
    pub(crate) fn prefix_bytes(&self) -> usize {
        self.prefix.as_ref().map_or(0, |prefix| prefix.bytes())
    }

    /// The prefix cache's current byte budget (0 when it is off or fully shed).
    #[allow(dead_code)]
    pub(crate) fn prefix_budget_bytes(&self) -> usize {
        self.prefix.as_ref().map_or(0, |prefix| prefix.budget_bytes())
    }

    /// Retire the kept decode graphs (`LELEKA_DECODE_GRAPH_REUSE`): the drafter lets go of their bank, the shared
    /// experts are unpinned, then the assembly closes. Nothing happens when none is kept.
    pub(super) fn retire_held(&mut self) {
        let Self { held, executor, binding, moe, state, .. } = self;
        let binding: &ModelBinding = binding;
        held.invalidate(|| retire_kept(executor, binding, moe, &mut state.broken));
    }

    /// Close every owner in dependency order; the first failure is reported after all were attempted.
    pub(crate) fn close(mut self) -> Result<()> {
        self.retire_held();
        drop(self.conversation);
        // the span cache retains registered-source spans of the bank `moe` closes below
        drop(self.tier.residency);
        let mut first: Option<Error> = None;
        let mut note = |result: Result<()>| {
            if let Err(error) = result {
                first.get_or_insert(error);
            }
        };
        note(self.history.close());
        note(self.ple_history.release().map_err(|_| Error::CudaExecution));
        note(self.ple_scratch.release().map_err(|_| Error::CudaExecution));
        drop(self.arena);
        if let Some(cache) = self.expert_cache {
            note(cache.close().map_err(|e| super::super::super::original_serve_verifier::driver_error(&e)));
        }
        note(self.executor.close());
        note(self.draft.close());
        drop((self.session, self.pool, self.kar));
        note(self.moe.close());
        note(self.dense.close());
        // the prompt path's token table may alias the native embedding's mapped copy: it goes first
        note(self.embedding.close());
        note(self.output.close());
        first.map_or(Ok(()), Err)
    }

    pub(in super::super) fn mark_broken(&mut self, error: Error) {
        self.state.broken.get_or_insert(error);
    }
}
