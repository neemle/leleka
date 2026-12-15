//! PromptDeviceRows PLE and read: applies the per-layer PLE step to the staged rows, checks and resolves the PLE
//! weights of the binding, and reads the rows to the device for a GR role.

use super::{
    Context, DenseWeightCache, Error, GrRole, ModelBinding, OriginalDeviceGrRead, OriginalDeviceResidual,
    OriginalPromptDevice, PromptDeviceRead, PromptDeviceRows, PromptPleHistory, PromptWeights, Result,
    micro_driver_error, run_transfer,
};

impl<'source, 'arena, 'loan, 'ctx> PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    pub(in crate::qwen_forward) fn apply_ple(
        mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        producer: &mut OriginalPromptDevice<'ctx>,
        history: &mut PromptPleHistory<'ctx>,
    ) -> Result<Self> {
        let at = |site: &'static str| {
            move |e: Error| {
                crate::bringup_trace!("DBG apply_ple {site} err {e:?}");
                e
            }
        };
        self.check_ple(binding, cache, history).map_err(at("check_ple"))?;
        let context = self.sources.context;
        let weights = Self::ple_weights(binding, cache, context).map_err(at("ple_weights"))?;
        self.device = run_transfer(PromptWeights::new(binding, cache), context, producer, (), |producer, workspace| {
            producer.apply_ple(self.device, workspace, weights, &mut history.device).map_err(micro_driver_error)
        })
        .map_err(at("run_transfer"))?;
        self.sources.validate(binding, cache).map_err(at("validate"))?;
        history.completed_rows = Some(self.sources.rows.len());
        if let Some(phase) = self.sources.original_phase()? {
            phase.ple_complete()?;
        }
        self.sources.validated = 0;
        Ok(self)
    }
    fn check_ple(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        history: &PromptPleHistory<'ctx>,
    ) -> Result<()> {
        self.sources.validate(binding, cache)?;
        if self.sources.validated != self.sources.rows.len()
            || self.sources.role != GrRole::Attention(1)
            || !history.binding.matches(&binding.identity())
            || history.completed_rows.is_some()
            || history.prior.next_position() != self.sources.rows[0].input.position().get()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn ple_weights<'w>(
        binding: &ModelBinding,
        cache: &'w DenseWeightCache<'ctx>,
        context: &Context<'_>,
    ) -> Result<leleka_cuda_driver::PleClosedWeights<'w, 'ctx>> {
        let entry = cache.ple(binding, context)?;
        if !entry.weights.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(leleka_cuda_driver::PleClosedWeights {
            key: cache.ple_key(entry)?,
            value: cache.ple_value(entry)?,
            aux: cache.ple_aux(entry)?,
        })
    }
    pub(in crate::qwen_forward) fn read(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        producer: &mut OriginalPromptDevice<'ctx>,
        role: GrRole,
    ) -> Result<PromptDeviceRead<'source, 'arena, 'loan, 'ctx>> {
        self.sources.begin_read(binding, cache, role)?;
        let context = self.sources.context;
        let device = Self::read_device(self.device, PromptWeights::new(binding, cache), context, producer, role)?;
        self.sources.validate(binding, cache)?;
        if let Some(phase) = self.sources.original_phase()? {
            phase.read(role)?;
        }
        let mut sources = self.sources;
        sources.validated = 0;
        Ok(PromptDeviceRead { sources, device })
    }
    fn read_device(
        device: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        weights: PromptWeights<'_, 'ctx>,
        context: &Context<'_>,
        producer: &mut OriginalPromptDevice<'ctx>,
        role: GrRole,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        let PromptWeights { binding, dense: cache } = weights;
        let resident = cache.gr(binding, role)?;
        if !resident.weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let [gamma, down, up, inject] = cache.gr_buffers(resident)?.map(|w| w.ok_or(Error::IdentityMismatch));
        run_transfer(weights, context, producer, (), |producer, workspace| {
            producer
                .read_gr(device, workspace, [gamma?, down?, up?, inject?], resident.weights.epsilon())
                .map_err(micro_driver_error)
        })
    }
}
