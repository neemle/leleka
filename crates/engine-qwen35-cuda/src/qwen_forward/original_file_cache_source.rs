//! Actual Original file-source/cache startup and lent-slot refill seams.
//! Unselected source: no binding, source bytes or cache indices certify a model.
use super::{
    contract::{Error, Result},
    original_cache_startup::OriginalRankedExperts,
};
use crate::model_binding::weight_binding::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{
    Context, OriginalExpertCache, OriginalExpertStager, OriginalFileExpertBlob, OriginalStagerOptions,
};

pub(crate) struct OriginalFileCacheSource<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    stager: Option<OriginalExpertStager<'ctx>>,
}
impl<'ctx> OriginalFileCacheSource<'ctx> {
    pub(crate) fn open(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        options: OriginalStagerOptions,
        remaining_host_allowance: usize,
    ) -> Result<Self> {
        let lease = binding.original_file_expert_source().map_err(|_| Error::IdentityMismatch)?;
        binding.validate_original_file_expert_source(&lease).map_err(|_| Error::IdentityMismatch)?;
        let stager = context.original_file_expert_stager(lease, options, remaining_host_allowance).map_err(driver)?;
        let owner = Self { binding: binding.identity(), context, stager: Some(stager) };
        owner.validate(binding, context)?;
        Ok(owner)
    }
    pub(crate) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        let source = self.stager.as_ref().ok_or(Error::IdentityMismatch)?.retained_file_source().map_err(driver)?;
        binding.validate_original_file_expert_source(source).map_err(|_| Error::IdentityMismatch)
    }
    pub(crate) fn stager(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&mut OriginalExpertStager<'ctx>> {
        self.validate(binding, context)?;
        self.stager.as_mut().ok_or(Error::IdentityMismatch)
    }
    fn blob(
        &self,
        binding: &ModelBinding,
        layer: usize,
        expert: usize,
        allowance: usize,
    ) -> Result<OriginalFileExpertBlob<'ctx>> {
        self.validate(binding, self.context)?;
        let layer = u8::try_from(layer).map_err(|_| Error::InvalidLayer)?;
        let expert = u32::try_from(expert).map_err(|_| Error::InvalidExpert)?;
        let blob =
            self.stager.as_ref().ok_or(Error::IdentityMismatch)?.file_blob(layer, expert, allowance).map_err(driver)?;
        self.validate(binding, self.context)?;
        Ok(blob)
    }
    /// generate.cpp2949..2985: ranked order, per-layer skips, blocking copy
    /// per admitted pair, then the real first-slot byte readback.
    pub(crate) fn fill_profile(
        &self,
        binding: &ModelBinding,
        cache: &mut OriginalExpertCache<'ctx>,
        profile: &OriginalRankedExperts,
        remaining_host_allowance: usize,
    ) -> Result<usize> {
        self.validate(binding, self.context)?;
        let filled = self.fill_ranked(binding, cache, profile, remaining_host_allowance)?;
        if filled > 0 {
            let &(layer, expert) = profile.pairs().first().ok_or(Error::IdentityMismatch)?;
            let slot = usize::try_from(cache.slot_of(usize::from(layer), usize::from(expert)))
                .map_err(|_| Error::IdentityMismatch)?;
            let blob = self.blob(binding, usize::from(layer), usize::from(expert), remaining_host_allowance)?;
            cache.verify_file_slot(slot, &blob).map_err(driver)?;
        }
        self.validate(binding, self.context)?;
        Ok(filled)
    }
    fn fill_ranked(
        &self,
        binding: &ModelBinding,
        cache: &mut OriginalExpertCache<'ctx>,
        profile: &OriginalRankedExperts,
        remaining_host_allowance: usize,
    ) -> Result<usize> {
        let per_layer = cache.per_layer_admission();
        let want = if per_layer { profile.pairs().len() } else { profile.pairs().len().min(cache.slots()) };
        let mut filled = 0usize;
        for &(layer, expert) in &profile.pairs()[..want] {
            let slot = cache.admit(usize::from(layer), usize::from(expert)).map_err(driver)?;
            if slot < 0 {
                if per_layer {
                    continue;
                }
                break;
            }
            self.issue_one(
                binding,
                cache,
                (usize::from(layer), usize::from(expert), slot as usize),
                (remaining_host_allowance, true),
            )?;
            filled += 1;
        }
        Ok(filled)
    }
    /// Original lent entries are visited in logical layer/expert order; their
    /// actual slot owners remain unchanged. Queued default is one final wait.
    /// This is issue-only so multi-card callers can issue every card first.
    pub(crate) fn refill_issue(
        &self,
        binding: &ModelBinding,
        cache: &mut OriginalExpertCache<'ctx>,
        remaining_host_allowance: usize,
        blocking: bool,
    ) -> Result<usize> {
        self.validate(binding, self.context)?;
        let mut filled = 0usize;
        let shape = binding.routed_shape();
        for layer in 0..shape.layers {
            for expert in 0..shape.experts {
                let slot = cache.slot_of(layer, expert);
                if slot < 0 {
                    continue;
                }
                if cache.needs_refill(slot as usize).map_err(driver)? != Some((layer, expert)) {
                    continue;
                }
                self.issue_one(binding, cache, (layer, expert, slot as usize), (remaining_host_allowance, blocking))?;
                filled += 1;
            }
        }
        self.validate(binding, self.context)?;
        Ok(filled)
    }
    fn issue_one(
        &self,
        binding: &ModelBinding,
        cache: &mut OriginalExpertCache<'ctx>,
        (layer, expert, slot): (usize, usize, usize),
        (remaining_host_allowance, blocking): (usize, bool),
    ) -> Result<()> {
        let allowance = remaining_host_allowance
            .checked_sub(cache.pending_file_host_bytes().map_err(driver)?)
            .ok_or(Error::InputAllocation)?;
        let blob = self.blob(binding, layer, expert, allowance)?;
        if blocking {
            cache.fill_file_slot_blocking(slot, blob).map_err(driver)?;
        } else {
            cache.fill_file_slot_queued(slot, blob).map_err(driver)?;
        }
        Ok(())
    }
    pub(crate) fn refill_wait(&self, binding: &ModelBinding, cache: &mut OriginalExpertCache<'ctx>) -> Result<()> {
        self.validate(binding, self.context)?;
        cache.sync_queued().map_err(driver)?;
        self.validate(binding, self.context)
    }
    pub(crate) fn host_charge_bytes(&self) -> Result<usize> {
        Ok(self.stager.as_ref().ok_or(Error::IdentityMismatch)?.host_charge_bytes())
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.stager.take().ok_or(Error::IdentityMismatch)?.close().map_err(driver)
    }
}
fn driver(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}
