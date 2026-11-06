//! Moved out of the parent module by STRA-338: impl MoeWeightCache.

#[allow(unused_imports)]
use super::*;

impl<'ctx> MoeWeightCache<'ctx> {
    /// Explicit selected factory: real arena-backed MMQ, with no second
    /// X/weight/GU/H/Q8/Down payload bank or old host-window prefill owner.
    /// The caller loads/adopts the authentic model bank before this boundary.
    /// `mtp_pack_experts`: also upload the pinned MTP pack's expert bank (675 MiB). Only the pack-driven draft (no RT directory) reads it;
    /// see `new_with_mtp_experts`.
    pub(crate) fn new_original_prompt_arena(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        options: leleka_cuda_driver::PrefillLayoutOptions,
        mtp_pack_experts: bool,
    ) -> Result<Self> {
        let capacity = u32::try_from(options.capacity).map_err(|_| Error::InvalidDimension)?;
        if !(1..=8192).contains(&capacity) || binding.layer_count() != 48 {
            return Err(Error::InvalidDimension);
        }
        crate::bringup_trace!("DBG arena: start capacity={capacity}");
        let (lease, members) = binding.retained_expert_bank_members().map_err(|e| {
            crate::bringup_trace!("DBG arena members err: {e:?}");
            binding_error(e)
        })?;
        crate::bringup_trace!("DBG arena: members ok ({})", members.len());
        let mut workspace = context.native_integer_iq3_mmq_original_formats_workspace().map_err(|e| {
            crate::bringup_trace!("DBG arena step 1 driver err: {e:?}");
            driver_error(e)
        })?;
        if let Err(primary) = workspace.enable_original_expert_group_arena(capacity) {
            let _ = workspace.close();
            return Err(driver_error(primary));
        }
        crate::bringup_trace!("DBG arena: workspace+group arena ok");
        let mut cache = match Self::assemble_mmq_with_mtp_experts(binding, context, workspace, mtp_pack_experts) {
            Ok(c) => c,
            Err(e) => {
                crate::bringup_trace!("DBG arena assemble_mmq err: {e:?}");
                return Err(e);
            }
        };
        crate::bringup_trace!("DBG arena: assemble_mmq ok");
        cache.original_prompt_mmq = true;
        cache.mmq_policy = MmqRoutingPolicy::NativeIntegerIq3;
        let result = (|| {
            // Create persistent actual streams/events before model cache fills.
            // Slot count comes from the same options used to carve the arena.
            cache.original_copy_schedule = Some(
                context
                    .original_mmq_copy_schedule(options.original_ring_slots().map_err(|e| {
                        crate::bringup_trace!("DBG arena step 2 driver err: {e:?}");
                        driver_error(e)
                    })?)
                    .map_err(|e| {
                        crate::bringup_trace!("DBG arena step 3 driver err: {e:?}");
                        driver_error(e)
                    })?,
            );
            cache.original_prompt_device =
                Some(context.original_moe_prompt_device(capacity as usize).map_err(|e| {
                    crate::bringup_trace!("DBG arena step 4 driver err: {e:?}");
                    driver_error(e)
                })?);
            cache.original_expert_bank = Some(Rc::new(context.mapped_expert_bank(lease, members).map_err(|e| {
                crate::bringup_trace!("DBG arena step 5 driver err: {e:?}");
                driver_error(e)
            })?));
            let schedule = cache.original_copy_schedule.as_ref().ok_or(Error::IdentityMismatch)?;
            let bank = cache.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?;
            cache.original_prompt_metadata_bytes = schedule
                .metadata_bytes()
                .map_err(|e| {
                    crate::bringup_trace!("DBG arena step 6 driver err: {e:?}");
                    driver_error(e)
                })?
                .checked_add(bank.metadata_bytes())
                .and_then(|n| n.checked_add(leleka_cuda_driver::OriginalPromptLeaseIdentity::metadata_bytes()))
                .ok_or(Error::Overflow)?;
            if cache.original_prompt_metadata_bytes > 16 << 20 {
                return Err(Error::InputAllocation);
            }
            crate::bringup_trace!("DBG arena: schedule/device/bank ok");
            cache.room(0).map_err(|e| {
                crate::bringup_trace!("DBG arena room err: {e:?}");
                e
            })?;
            cache.validate(binding, context).map_err(|e| {
                crate::bringup_trace!("DBG arena validate err: {e:?}");
                e
            })
        })();
        if let Err(primary) = result {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }

    /// Start (`true`: zeroed counts) or stop collecting the prompt chunks' routed rows per (layer, expert).
    pub(in crate::qwen_forward) fn capture_prompt_routing(&mut self, on: bool, decay: f32) {
        self.prompt_routing = on.then(|| (vec![0f32; 48 * 512], decay));
    }
    /// The counts collected since `capture_prompt_routing(true)` (`layer * 512 + expert`), capture off afterwards.
    pub(in crate::qwen_forward) fn take_prompt_routing(&mut self) -> Option<Vec<f32>> {
        self.prompt_routing.take().map(|(counts, _)| counts)
    }

    /// End the prompt chunk's expert stream, if any (idempotent; every forward exit calls it).
    pub(in crate::qwen_forward) fn end_prompt_stream(&mut self) -> Result<()> {
        match self.original_copy_schedule.as_mut() {
            Some(schedule) => schedule.end_prompt_stream().map_err(driver_error),
            None => Ok(()),
        }
    }

    /// The registered retained model bank the prompt path streams from: also the source of the VRAM expert
    /// tier's fills, lent-slot refills, adaptive swaps and PCIe copies.
    pub(crate) fn original_expert_bank(&self) -> Option<Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>> {
        self.original_expert_bank.clone()
    }

    /// The registered gate/up/down spans of routed expert `expert` of `layer` (generate.cpp `srcp->blob(l, e)`:
    /// the bytes of one native expert, in the `native_expert::Format` order the window kernels read).
    pub(crate) fn original_expert_spans(
        &self,
        binding: &ModelBinding,
        layer: u32,
        expert: u32,
    ) -> Result<[ResidentExpertBankSpan; 3]> {
        let bank = self.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?;
        if layer >= 48 || expert >= 512 {
            return Err(Error::InvalidExpert);
        }
        let selected = std::array::from_fn(|i| (expert + i as u32) % 512);
        let bound = binding.moe_expert_weights(layer, selected).map_err(binding_error)?;
        let members = [(&bound, 0)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
            let operation = (|| {
                source.validate_binding(binding).map_err(binding_error)?;
                for role in roles {
                    let key = source.descriptor(0, role).map_err(binding_error)?;
                    if key.layer != layer || key.expert != Some(expert) {
                        return Err(Error::IdentityMismatch);
                    }
                }
                let spans = [
                    source.mapped_span(0, roles[0]).map_err(binding_error)?,
                    source.mapped_span(0, roles[1]).map_err(binding_error)?,
                    source.mapped_span(0, roles[2]).map_err(binding_error)?,
                ];
                if !bank.eligible(&spans) {
                    return Err(Error::IdentityMismatch);
                }
                Ok(spans)
            })();
            let finish = source.finish().map_err(binding_error);
            match operation {
                Err(e) => Err(e),
                Ok(v) => {
                    finish?;
                    Ok(v)
                }
            }
        })
    }

    /// Resolve genuine whole shared G/U/D/scalar buffers before lending any of
    /// them to the device program. Protect all four against cache eviction.
    pub(in super::super) fn original_shared_layer(
        &mut self,
        binding: &ModelBinding,
        layer: LayerId,
    ) -> Result<[MoeWeightDescriptor; 4]> {
        let weights =
            binding.moe_expert_weights(layer.get(), std::array::from_fn(|i| i as u32)).map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding.moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[0]).map_err(binding_error)?,
            binding.moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[1]).map_err(binding_error)?,
            binding.moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[2]).map_err(binding_error)?,
            binding.moe_shared_scalar_descriptor(&weights).map_err(binding_error)?,
        ];
        crate::qwen_forward::shared_expert_workspace::validate_descriptors(&keys)?;
        if keys.iter().any(|key| key.layer != layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        for (i, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, &keys, || {
                if i == 3 {
                    binding.moe_shared_scalar(&weights).map_err(binding_error)
                } else {
                    Ok(binding
                        .moe_expert_block(&weights, MoeExpertSelection::Shared, roles[i], 0, key.rows)
                        .map_err(binding_error)?
                        .into_bytes())
                }
            })?;
        }
        self.room_protected(0, &keys)?;
        Ok(keys)
    }
}
