//! Moved out of the parent module by STRA-338: impl PromptDeviceRows (2).

#[allow(unused_imports)]
use super::*;

impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    pub(in crate::qwen_forward) fn apply_ple(
        mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        producer: &mut OriginalPromptDevice<'ctx>,
        history: &mut PromptPleHistory<'ctx>,
    ) -> Result<Self> {
        self.sources.validate(binding, cache)?;
        if self.sources.validated != self.sources.rows.len()
            || self.sources.role != GrRole::Attention(1)
            || !history.binding.matches(&binding.identity())
            || history.completed_rows.is_some()
            || history.prior.next_position() != self.sources.rows[0].input.position().get()
        {
            return Err(Error::IdentityMismatch);
        }
        let context = self.sources.context;
        let entry = cache.ple(binding, context)?;
        if !entry.weights.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let weights = leleka_cuda_driver::PleClosedWeights {
            key: cache.ple_key(entry)?,
            value: cache.ple_value(entry)?,
            aux: cache.ple_aux(entry)?,
        };
        let result = (|| {
            let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
            producer.apply_ple(self.device, &mut workspace, weights, &mut history.device).map_err(micro_driver_error)
        })();
        if producer.is_failed() {
            cache.transport_failure_flag(binding, context)?.set(true)
        }
        self.device = result?;
        self.sources.validate(binding, cache)?;
        history.completed_rows = Some(self.sources.rows.len());
        if let Some(phase) = self.sources.original_phase()? {
            phase.ple_complete()?;
        }
        self.sources.validated = 0;
        Ok(self)
    }
    pub(in crate::qwen_forward) fn read(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        producer: &mut OriginalPromptDevice<'ctx>,
        role: GrRole,
    ) -> Result<PromptDeviceRead<'source, 'arena, 'loan, 'ctx>> {
        self.sources.validate(binding, cache)?;
        if self.sources.validated != self.sources.rows.len() || self.sources.role != role {
            return Err(Error::IdentityMismatch);
        }
        if let Some(phase) = self.sources.original_phase()? {
            phase.prepare_read(role)?;
        }
        let context = self.sources.context;
        let resident = cache.gr(binding, role)?;
        if !resident.weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let [gamma, down, up, inject] = cache.gr_buffers(resident)?.map(|w| w.ok_or(Error::IdentityMismatch));
        let result = (|| {
            let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
            producer
                .read_gr(self.device, &mut workspace, [gamma?, down?, up?, inject?], resident.weights.epsilon())
                .map_err(micro_driver_error)
        })();
        if producer.is_failed() {
            cache.transport_failure_flag(binding, context)?.set(true)
        }
        let device = result?;
        self.sources.validate(binding, cache)?;
        if let Some(phase) = self.sources.original_phase()? {
            phase.read(role)?;
        }
        let mut sources = self.sources;
        sources.validated = 0;
        Ok(PromptDeviceRead { sources, device })
    }
}
