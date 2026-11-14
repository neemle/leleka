//! Bounded append of QSA K/V through a stage, and the close of the owner including the pinned host mapping, which is
//! retained instead of freed when a poisoned context cannot prove DMA completion.

use super::{
    CompletedQsaKvAppend, Error, MappedAllocation, NativeBatchWorkspace, QsaKvInputs, QsaPromptKv, Result,
    StagedAppend, combine,
};

impl<'ctx> QsaPromptKv<'ctx> {
    /// Appends `inputs` (at most `limit` rows) after `staged.prior` through `staged.stage`.
    pub(in super::super) fn append_bounded(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        staged: StagedAppend<'_, 'ctx>,
        inputs: &QsaKvInputs<'_, '_>,
        limit: usize,
    ) -> Result<CompletedQsaKvAppend> {
        let StagedAppend { stage, prior } = staged;
        let QsaKvInputs { keys, values, t } = inputs;
        let (keys, values, t) = (*keys, *values, *t);
        self.validate_snapshot(prior)?;
        stage.validate(self.context)?;
        workspace.validate_context(self.context)?;
        let (k, v) = self.check_append((workspace, stage), prior, (keys, values, t), limit)?;
        let (pages, end) = self.append_pages((workspace, stage), prior, (k, v, t), false)?;
        Ok(self.publish_append(stage, prior, (pages, end), t))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.current = None;
        self.mapped_current = None;
        let mut r = Ok(());
        if let Some(o) = self.resolver.take() {
            r = combine(r, o.close());
        }
        if let Some(m) = self.mapped.take() {
            r = combine(r, self.close_mapped(m));
        }
        combine(r, self.pools.close())
    }
    /// Closing while failed Context cannot prove DMA complete: retain actual pinned host allocation/library just
    /// as actual device owners are retained on poison. Otherwise drain, pop, and only then free the allocation.
    fn close_mapped(&self, m: MappedAllocation) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(m);
            return Err(Error::ContextPoisoned);
        }
        let g = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                std::mem::forget(m);
                return Err(e);
            }
        };
        let sync = self.context.driver.api.synchronize();
        let pop = g.finish();
        let safe = sync.is_ok() && pop.is_ok();
        let drained = combine(sync, pop);
        if !safe {
            self.context.poisoned.set(true);
            std::mem::forget(m);
            return drained;
        }
        // Re-enter the exact Context only after drain AND pop proved completion.
        // No uncertain launch input is freed by this cleanup.
        combine(drained, self.free_mapped(m))
    }
    fn free_mapped(&self, mut m: MappedAllocation) -> Result<()> {
        match self.context.enter() {
            Ok(g) => {
                let free = m.close();
                let pop = g.finish();
                if free.is_err() || pop.is_err() {
                    self.context.poisoned.set(true);
                }
                combine(free, pop)
            }
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    }
}
