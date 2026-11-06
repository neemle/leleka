//! Moved out of the parent module by STRA-338: impl OriginalServeStack (3).

#[allow(unused_imports)]
use super::*;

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

    /// Close every owner in dependency order; the first failure is reported after all were attempted.
    pub(crate) fn close(self) -> Result<()> {
        let Self {
            conversation,
            residency,
            history,
            ple_history,
            ple_scratch,
            arena,
            expert_cache,
            executor,
            draft,
            session,
            pool,
            kar,
            moe,
            dense,
            output,
            embedding,
            ..
        } = self;
        drop(conversation);
        // the span cache retains registered-source spans of the bank `moe` closes below
        drop(residency);
        let mut first: Option<Error> = None;
        let mut note = |result: Result<()>| {
            if let Err(error) = result {
                first.get_or_insert(error);
            }
        };
        note(history.close());
        note(ple_history.release().map_err(|_| Error::CudaExecution));
        note(ple_scratch.release().map_err(|_| Error::CudaExecution));
        drop(arena);
        if let Some(cache) = expert_cache {
            note(cache.close().map_err(|e| super::super::super::original_serve_verifier::driver_error(&e)));
        }
        note(executor.close());
        note(draft.close());
        drop((session, pool, kar));
        note(moe.close());
        note(dense.close());
        // the prompt path's token table may alias the native embedding's mapped copy: it goes first
        note(embedding.close());
        note(output.close());
        first.map_or(Ok(()), Err)
    }

    pub(in super::super) fn mark_broken(&mut self, error: Error) {
        self.broken.get_or_insert(error);
    }
}
