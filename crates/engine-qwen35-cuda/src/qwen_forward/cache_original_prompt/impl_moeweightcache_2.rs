//! Moved out of the parent module by STRA-338: impl MoeWeightCache (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> MoeWeightCache<'ctx> {
    /// Genuine device FFN read -> router/shared -> ascending groups of16 ->
    /// weighted combine, preserving the affine arena loan through final drain.
    /// The outer PromptDeviceRead authenticates every chronological session row
    /// before this call and performs the following GR injection itself.
    pub(in crate::qwen_forward) fn original_prompt_moe<'arena, 'loan>(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        layer: LayerId,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        shared: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
        self.validate(binding, self.context)?;
        if !self.original_prompt_mmq || self.original_prompt_device.is_none() || self.original_expert_bank.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let retained = dense.retained_context(binding, self.context)?;
        if !std::ptr::eq(retained, self.context) {
            return Err(Error::IdentityMismatch);
        }
        let keys = self.original_shared_layer(binding, layer)?;
        let formats = [native_format(keys[0])?, native_format(keys[1])?, native_format(keys[2])?];
        let router = dense.router(binding, layer.get())?;
        let main = &self.main;
        let raw = |i: usize| -> Result<&DeviceBuffer<'ctx>> {
            let entry = main.get(&keys[i]).ok_or(Error::IdentityMismatch)?;
            if entry.charged_bytes != keys[i].bytes {
                return Err(Error::IdentityMismatch);
            }
            match &entry.weight {
                EncodedWeight::Raw(b) => Ok(b),
                _ => Err(Error::IdentityMismatch),
            }
        };
        let weights = [router, raw(3)?, raw(0)?, raw(1)?, raw(2)?];
        let bank = Rc::clone(self.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?);
        let program = self.original_prompt_device.as_mut().ok_or(Error::IdentityMismatch)?;
        let mmq = self.mmq_workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        let schedule = self.original_copy_schedule.as_mut().ok_or(Error::IdentityMismatch)?;
        let finite = &mut self.original_finite_experts;
        let span_cache = &mut self.original_span_cache;
        let span_cache_on = span_cache_enabled();
        if span_cache_on && span_cache.0 != Rc::as_ptr(&bank) as usize {
            *span_cache = (Rc::as_ptr(&bank) as usize, Vec::new());
        }
        schedule.validate_context(self.context).map_err(driver_error)?;
        let context = self.context;
        let drain = Some(context as &dyn prof::Drain);
        let last_layer = layer.get() + 1 == binding.layer_count();
        let result = (|| {
            if layer.get() == 0
                && !schedule.prompt_stream_active()
                && let Some((minimum, bytes_per_second)) = prompt_stream_settings()
                && read.rows() >= minimum
                && !bank.pageable()
            {
                // the whole chunk's expert stream starts with the first MoE layer
                schedule.begin_prompt_stream(&read, &bank, 0, bytes_per_second).map_err(driver_error)?;
                crate::bringup_trace!("DBG prefill stream: begin rows={}", read.rows());
            }
            // High-only is the selected literal Original mixed BF16 policy.
            let prepare_span = prof::span(PStage::MoePrepare, drain);
            let mut layer_program = program.prepare(read, shared, weights, formats, false).map_err(driver_error)?;
            drop(prepare_span);
            if let Some((routing, decay)) = self.prompt_routing.as_mut() {
                // seed capture: the routed rows per expert are already on the host (grouping read the route IDs);
                // the first layer of a chunk fades the earlier chunks' counts (decay 1: none)
                if layer.get() == 0 && *decay != 1.0 {
                    routing.iter_mut().for_each(|v| *v *= *decay);
                }
                for (&expert, &rows) in layer_program.experts().iter().zip(layer_program.counts()) {
                    routing[layer.get() as usize * 512 + expert as usize] += rows as f32;
                }
            }
            let spans_span = prof::span(PStage::MoeSpans, None);
            let mut sources: Vec<[ResidentExpertBankSpan; 3]> = Vec::new();
            sources.try_reserve_exact(layer_program.experts().len()).map_err(|_| Error::InputAllocation)?;
            let mut routed_formats = None;
            for &expert in layer_program.experts() {
                // These are binding-resolved weights, not a synthetic RouteRow.
                // The expert itself is the actual GPU route's authenticated ID.
                let selected = std::array::from_fn(|i| (expert + i as u32) % 512);
                let bound = binding.moe_expert_weights(layer.get(), selected).map_err(binding_error)?;
                let members = [(&bound, 0)];
                let bit = layer.get() as usize * 512 + expert as usize;
                let admitted = bit < 48 * 512 && finite[bit / 64] >> (bit % 64) & 1 == 1;
                if span_cache_on
                    && admitted
                    && let Some((spans, format)) = span_cache.1.get(bit).and_then(Option::as_ref)
                {
                    // the same checks the walk below ends with, on the spans it resolved when this expert was admitted
                    if !bank.eligible(spans) {
                        return Err(Error::IdentityMismatch);
                    }
                    if routed_formats.is_some_and(|previous| previous != *format) {
                        return Err(Error::IdentityMismatch);
                    }
                    routed_formats = Some(*format);
                    sources.push(spans.clone());
                    continue;
                }
                let ((span, scanned), format) = binding.with_moe_routed_source(&members, binding_error, |source| {
                    let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
                    let operation = (|| {
                        source.validate_binding(binding).map_err(binding_error)?;
                        let keys = [
                            source.descriptor(0, roles[0]).map_err(binding_error)?,
                            source.descriptor(0, roles[1]).map_err(binding_error)?,
                            source.descriptor(0, roles[2]).map_err(binding_error)?,
                        ];
                        if keys.iter().any(|key| key.layer != layer.get() || key.expert != Some(expert)) {
                            return Err(Error::IdentityMismatch);
                        }
                        let formats = [
                            original_dual_layout(keys[0])?.ok_or(Error::InvalidDimension)?.0,
                            original_dual_layout(keys[1])?.ok_or(Error::InvalidDimension)?.0,
                            original_dual_layout(keys[2])?.ok_or(Error::InvalidDimension)?.0,
                        ];
                        // The whole finite admission of an expert's immutable bank bytes runs once per bank;
                        // later chunks take the same descriptor/geometry-checked span without the rescan. An expert
                        // the copy ring stages through page-locked host buffers (a pageable bank) is checked by the
                        // stager's helpers on the bytes they copy, so the source is not read twice.
                        let located = [
                            source.bank_span(0, roles[0]).map_err(binding_error)?,
                            source.bank_span(0, roles[1]).map_err(binding_error)?,
                            source.bank_span(0, roles[2]).map_err(binding_error)?,
                        ];
                        let (spans, scanned) = if admitted || bank.host_staged(&located) {
                            (located, false)
                        } else {
                            (
                                [
                                    source.mapped_span(0, roles[0]).map_err(binding_error)?,
                                    source.mapped_span(0, roles[1]).map_err(binding_error)?,
                                    source.mapped_span(0, roles[2]).map_err(binding_error)?,
                                ],
                                true,
                            )
                        };
                        if !bank.eligible(&spans) {
                            return Err(Error::IdentityMismatch);
                        }
                        Ok(((spans, scanned), formats))
                    })();
                    // Actual retained immutable spans survive this source fence;
                    // every later DMA holds the real bank owner, not this scope.
                    let finish = source.finish().map_err(binding_error);
                    match operation {
                        Err(e) => Err(e),
                        Ok(v) => {
                            finish?;
                            Ok(v)
                        }
                    }
                })?;
                if bit >= 48 * 512 {
                    return Err(Error::InvalidExpert);
                }
                if scanned {
                    finite[bit / 64] |= 1 << (bit % 64);
                }
                if routed_formats.is_some_and(|previous| previous != format) {
                    return Err(Error::IdentityMismatch);
                }
                routed_formats = Some(format);
                if span_cache_on && admitted && !scanned {
                    if span_cache.1.is_empty() {
                        span_cache.1.resize_with(48 * 512, || None);
                    }
                    span_cache.1[bit] = Some((span.clone(), format));
                }
                sources.push(span);
            }
            let outside = bank
                .metadata_bytes()
                .checked_add(leleka_cuda_driver::OriginalPromptLeaseIdentity::metadata_bytes())
                .and_then(|n| {
                    n.checked_add(sources.capacity().checked_mul(std::mem::size_of::<[ResidentExpertBankSpan; 3]>())?)
                })
                .and_then(|n| n.checked_add(layer_program.metadata_bytes().ok()?))
                .ok_or(Error::Overflow)?;
            schedule.retain_host_metadata_charge(outside).map_err(driver_error)?;
            drop(spans_span);
            let ring_span = prof::span(PStage::MoeRing, drain);
            layer_program
                .execute_original_copy_ring(
                    mmq,
                    schedule,
                    layer.get() as usize,
                    Rc::clone(&bank),
                    routed_formats.ok_or(Error::IdentityMismatch)?,
                    &sources,
                )
                .map_err(driver_error)?;
            drop(ring_span);
            let _span = prof::span(PStage::MoeFinish, drain);
            let block = layer_program.finish(shared).map_err(driver_error)?;
            if last_layer && schedule.prompt_stream_active() {
                schedule.end_prompt_stream().map_err(driver_error)?;
            }
            Ok(block)
        })();
        if result.is_err() {
            // the stream never outlives a failed layer
            let _ = schedule.end_prompt_stream();
        }
        if self.context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
}
