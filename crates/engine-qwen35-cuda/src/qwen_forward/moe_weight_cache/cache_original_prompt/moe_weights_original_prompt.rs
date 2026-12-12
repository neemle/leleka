//! Entry point of one original-prompt MoE layer on the cache: borrows the disjoint owners the layer drives (shared
//! weights, copy ring, span state), prechecks binding and dense cache, and loads the router and shared weights raw.
//! The layer body itself is in `prompt_layer_fns`.

use super::prompt_layer_fns::{PromptIo, PromptParts, PromptWeightOwners, SpanScan, run_prompt_layer};
use super::{
    DenseWeightCache, DeviceBuffer, EncodedWeight, Entry, Error, GdnNativeFormat, HashMap, LayerId, ModelBinding,
    MoeWeightCache, MoeWeightDescriptor, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, Rc, Result,
    driver_error, native_format, span_cache_enabled,
};

impl<'ctx> MoeWeightCache<'ctx> {
    /// Genuine device FFN read -> router/shared -> ascending groups of16 ->
    /// weighted combine, preserving the affine arena loan through final drain.
    /// The outer PromptDeviceRead authenticates every chronological session row
    /// before this call and performs the following GR injection itself.
    pub(in crate::qwen_forward) fn original_prompt_moe<'arena, 'loan>(
        &mut self,
        owners: PromptWeightOwners<'_, 'ctx>,
        layer: LayerId,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        shared: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
        let PromptWeightOwners { binding, dense } = owners;
        self.original_prompt_precheck(binding, dense).map_err(|e| traced_site("moe precheck", e))?;
        let keys = self.original_shared_layer(binding, layer).map_err(|e| traced_site("moe shared_layer", e))?;
        let formats = shared_formats(&keys).map_err(|e| traced_site("moe shared_formats", e))?;
        let bank = Rc::clone(self.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?);
        let context = self.context;
        let mut parts =
            self.original_prompt_parts(owners, layer, &bank, &keys).map_err(|e| traced_site("moe parts", e))?;
        let result =
            run_prompt_layer(&mut parts, read, shared, formats).map_err(|e| traced_site("moe run_prompt_layer", e));
        if result.is_err() {
            // the stream never outlives a failed layer
            let _ = parts.io.schedule.end_prompt_stream();
        }
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }

    /// Borrow the disjoint cache owners one layer drives: the shared weights, the copy ring and the span state.
    fn original_prompt_parts<'s>(
        &'s mut self,
        owners: PromptWeightOwners<'s, 'ctx>,
        layer: LayerId,
        bank: &'s Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>,
        keys: &[MoeWeightDescriptor; 4],
    ) -> Result<PromptParts<'s, 'ctx>> {
        let PromptWeightOwners { binding, dense } = owners;
        let router = dense.router(binding, layer.get())?;
        let main = &self.main;
        let weights = shared_weights(router, main, keys)?;
        let context = self.context;
        let program = self.original_prompt_device.as_mut().ok_or(Error::IdentityMismatch)?;
        let mmq = self.mmq_workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        let schedule = self.original_copy_schedule.as_mut().ok_or(Error::IdentityMismatch)?;
        let span_cache_on = span_cache_enabled(&binding.settings().kv);
        let span_cache = &mut self.original_span_cache;
        if span_cache_on && span_cache.0 != Rc::as_ptr(bank) as usize {
            *span_cache = (Rc::as_ptr(bank) as usize, Vec::new());
        }
        schedule.validate_context(context).map_err(driver_error)?;
        let io = PromptIo { context, binding, layer, program, mmq, schedule, routing: self.prompt_routing.as_mut() };
        let finite = &mut self.original_finite_experts;
        Ok(PromptParts { io, scan: SpanScan { binding, layer, bank, finite, span_cache, span_cache_on }, weights })
    }

    fn original_prompt_precheck(&self, binding: &ModelBinding, dense: &DenseWeightCache<'ctx>) -> Result<()> {
        self.validate(binding, self.context)?;
        if !self.original_prompt_mmq || self.original_prompt_device.is_none() || self.original_expert_bank.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let retained = dense.retained_context(binding, self.context)?;
        if !std::ptr::eq(retained, self.context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

/// The raw encoded shared weight of one key, fully charged.
fn raw_weight<'a, 'ctx>(
    main: &'a HashMap<MoeWeightDescriptor, Entry<'ctx>>,
    key: &MoeWeightDescriptor,
) -> Result<&'a DeviceBuffer<'ctx>> {
    let entry = main.get(key).ok_or(Error::IdentityMismatch)?;
    if entry.charged_bytes != key.bytes {
        return Err(Error::IdentityMismatch);
    }
    match &entry.weight {
        EncodedWeight::Raw(b) => Ok(b),
        _ => Err(Error::IdentityMismatch),
    }
}

fn shared_formats(keys: &[MoeWeightDescriptor; 4]) -> Result<[GdnNativeFormat; 3]> {
    Ok([native_format(keys[0])?, native_format(keys[1])?, native_format(keys[2])?])
}

/// Router, scalar gate, then the shared Gate/Up/Down raw weights.
fn shared_weights<'a, 'ctx>(
    router: &'a DeviceBuffer<'ctx>,
    main: &'a HashMap<MoeWeightDescriptor, Entry<'ctx>>,
    keys: &[MoeWeightDescriptor; 4],
) -> Result<[&'a DeviceBuffer<'ctx>; 5]> {
    let [gate, up, down] = [raw_weight(main, &keys[0])?, raw_weight(main, &keys[1])?, raw_weight(main, &keys[2])?];
    Ok([router, raw_weight(main, &keys[3])?, gate, up, down])
}

/// Traces the site of a refused MoE step and passes the error on.
fn traced_site(site: &str, error: Error) -> Error {
    crate::bringup_trace!("DBG {site} err {error:?}");
    error
}
