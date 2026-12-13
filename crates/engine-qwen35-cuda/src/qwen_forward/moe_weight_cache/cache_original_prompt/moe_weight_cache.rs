//! Bring-up of the original prefill arena on `MoeWeightCache`: carves the arena from the prefill options, maps the
//! retained expert bank, builds the MMQ workspace with its expert group arena, and attaches the copy schedule and
//! prompt device. Also the prompt-routing capture, the end of a prompt expert stream and the per-expert span lookups.

use super::{
    Context, Error, LayerId, MmqRoutingPolicy, MmqWorkspace, ModelBinding, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, Rc, ResidentExpertBankSpan, Result, binding_error,
    driver_error,
};

/// The prefill layout options of the arena and the validated u32 capacity carved from them.
struct ArenaPlan {
    options: leleka_cuda_driver::PrefillLayoutOptions,
    capacity: u32,
}

/// The resident expert bank lease and the members mapped from it into the registered bank.
struct ExpertBankMapping {
    lease: leleka_model_format::qwen4exp::ResidentExpertBankLease,
    members: Vec<leleka_model_format::qwen4exp::ResidentExpertBankMember>,
}

impl<'ctx> MoeWeightCache<'ctx> {
    /// Explicit selected factory: real arena-backed MMQ, with no second
    /// X/weight/GU/H/Q8/Down payload bank or old host-window prefill owner.
    /// The caller loads/adopts the authentic model bank before this boundary.
    /// `mtp_pack_experts`: also upload the pinned MTP pack's expert bank (675 MiB). Only the pack-driven draft (no RT
    /// directory) reads it; see `new_with_mtp_experts`.
    pub(crate) fn new_original_prompt_arena(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        options: leleka_cuda_driver::PrefillLayoutOptions,
        mtp_pack_experts: bool,
    ) -> Result<Self> {
        let capacity = u32::try_from(options.capacity).map_err(|_| Error::InvalidDimension)?;
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidDimension);
        }
        crate::bringup_trace!("DBG arena: start capacity={capacity}");
        let mapping = Self::retained_bank_mapping(binding)?;
        let workspace = Self::arena_workspace(binding, context, capacity)?;
        let mut cache = Self::assemble_mmq_with_mtp_experts(binding, context, workspace, mtp_pack_experts)
            .inspect_err(|e| {
                crate::bringup_trace!("DBG arena assemble_mmq err: {e:?}");
            })?;
        crate::bringup_trace!("DBG arena: assemble_mmq ok");
        cache.original_prompt_mmq = true;
        cache.mmq_policy = MmqRoutingPolicy::NativeIntegerIq3;
        if let Err(primary) = cache.attach_arena_owners(binding, context, ArenaPlan { options, capacity }, mapping) {
            let _ = cache.close();
            return Err(primary);
        }
        Ok(cache)
    }

    /// The retained model bank's lease and members, traced as the arena bring-up steps.
    fn retained_bank_mapping(binding: &ModelBinding) -> Result<ExpertBankMapping> {
        let (lease, members) = binding.retained_expert_bank_members().map_err(|e| {
            crate::bringup_trace!("DBG arena members err: {e:?}");
            binding_error(e)
        })?;
        crate::bringup_trace!("DBG arena: members ok ({})", members.len());
        Ok(ExpertBankMapping { lease, members })
    }

    /// The original-formats integer MMQ workspace with its expert group arena enabled.
    fn arena_workspace(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        capacity: u32,
    ) -> Result<MmqWorkspace<'ctx>> {
        let q8_experts = binding.has_q8_routed_experts().map_err(binding_error)?;
        let mut workspace = context.native_integer_iq3_mmq_original_formats_workspace().map_err(|e| {
            crate::bringup_trace!("DBG arena step 1 driver err: {e:?}");
            driver_error(e)
        })?;
        if q8_experts {
            workspace.serve_q8_routed_experts();
        }
        if let Err(primary) = workspace.enable_original_expert_group_arena(capacity) {
            let _ = workspace.close();
            return Err(driver_error(primary));
        }
        crate::bringup_trace!("DBG arena: workspace+group arena ok");
        Ok(workspace)
    }

    /// The copy schedule, prompt device and registered bank, then the metadata charge, room and validation.
    fn attach_arena_owners(
        &mut self,
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        plan: ArenaPlan,
        mapping: ExpertBankMapping,
    ) -> Result<()> {
        let ArenaPlan { options, capacity } = plan;
        let ExpertBankMapping { lease, members } = mapping;
        // Create persistent actual streams/events before model cache fills.
        // Slot count comes from the same options used to carve the arena.
        let slots = options.original_ring_slots().map_err(|e| arena_driver_error(2, e))?;
        let mut schedule = context.original_mmq_copy_schedule(slots).map_err(|e| arena_driver_error(3, e))?;
        // EXPERIMENTAL, off by default:
        schedule.set_ring_prefetch(binding.settings().serve.prefill_ring_prefetch);
        schedule.set_ring_error_trace(crate::driver_errors_traced());
        self.original_copy_schedule = Some(schedule);
        let device = context.original_moe_prompt_device(capacity as usize).map_err(|e| arena_driver_error(4, e))?;
        self.original_prompt_device = Some(device);
        let bank = context.mapped_expert_bank(lease, members).map_err(|e| arena_driver_error(5, e))?;
        self.original_expert_bank = Some(Rc::new(bank));
        self.charge_prompt_metadata()?;
        crate::bringup_trace!("DBG arena: schedule/device/bank ok");
        self.room(0).inspect_err(|e| {
            crate::bringup_trace!("DBG arena room err: {e:?}");
        })?;
        self.validate(binding, context).inspect_err(|e| {
            crate::bringup_trace!("DBG arena validate err: {e:?}");
        })
    }

    fn charge_prompt_metadata(&mut self) -> Result<()> {
        let schedule = self.original_copy_schedule.as_ref().ok_or(Error::IdentityMismatch)?;
        let bank = self.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?;
        self.original_prompt_metadata_bytes = schedule
            .metadata_bytes()
            .map_err(|e| arena_driver_error(6, e))?
            .checked_add(bank.metadata_bytes())
            .and_then(|n| n.checked_add(leleka_cuda_driver::OriginalPromptLeaseIdentity::metadata_bytes()))
            .ok_or(Error::Overflow)?;
        if self.original_prompt_metadata_bytes > 16 << 20 {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    /// Start (`true`: zeroed counts) or stop collecting the prompt chunks' routed rows per (layer, expert).
    /// `entries` is the table length (`RoutedShape::table_len`); `None` stops.
    pub(in crate::qwen_forward) fn capture_prompt_routing(&mut self, entries: Option<usize>, decay: f32) {
        self.prompt_routing = entries.map(|entries| (vec![0f32; entries], decay));
    }
    /// The counts collected since `capture_prompt_routing(Some(..))` (`layer * experts + expert`), capture off
    /// afterwards.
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
        if layer >= binding.layer_count() || expert >= binding.expert_count() {
            return Err(Error::InvalidExpert);
        }
        let bound = binding.moe_expert_weights_leading(layer, expert).map_err(binding_error)?;
        let members = [(&bound, 0)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let operation = Self::expert_source_spans(binding, bank, source, layer, expert);
            let finish = source.finish().map_err(binding_error);
            operation.and_then(|spans| finish.map(|()| spans))
        })
    }

    fn expert_source_spans(
        binding: &ModelBinding,
        bank: &leleka_cuda_driver::MappedExpertBank<'ctx>,
        source: &mut crate::model_binding::weight_binding::MoeRoutedSourceScope<'_, '_>,
        layer: u32,
        expert: u32,
    ) -> Result<[ResidentExpertBankSpan; 3]> {
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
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
    }

    /// Resolve genuine whole shared G/U/D/scalar buffers before lending any of
    /// them to the device program. Protect all four against cache eviction.
    pub(in super::super) fn original_shared_layer(
        &mut self,
        binding: &ModelBinding,
        layer: LayerId,
    ) -> Result<[MoeWeightDescriptor; 4]> {
        let weights = binding.moe_expert_weights_first(layer.get()).map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let keys = shared_descriptors(binding, &weights, layer)?;
        for (i, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, &keys, || shared_bytes(binding, &weights, i, key))?;
        }
        self.room_protected(0, &keys)?;
        Ok(keys)
    }
}

fn arena_driver_error(step: u8, error: leleka_cuda_driver::Error) -> Error {
    crate::bringup_trace!("DBG arena step {step} driver err: {error:?}");
    driver_error(error)
}

/// The shared Gate/Up/Down descriptors and the scalar gate of one layer, all bound to that layer.
fn shared_descriptors(
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    layer: LayerId,
) -> Result<[MoeWeightDescriptor; 4]> {
    let shared = MoeExpertSelection::Shared;
    let keys = [
        binding.moe_weight_descriptor(weights, shared, MoeMatrixRole::Gate).map_err(binding_error)?,
        binding.moe_weight_descriptor(weights, shared, MoeMatrixRole::Up).map_err(binding_error)?,
        binding.moe_weight_descriptor(weights, shared, MoeMatrixRole::Down).map_err(binding_error)?,
        binding.moe_shared_scalar_descriptor(weights).map_err(binding_error)?,
    ];
    crate::qwen_forward::shared_expert_workspace::validate_descriptors(&keys, binding.dims())?;
    if keys.iter().any(|key| key.layer != layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(keys)
}

/// The host bytes of shared matrix `index` (the scalar gate is index 3).
fn shared_bytes(
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    index: usize,
    key: &MoeWeightDescriptor,
) -> Result<Box<[u8]>> {
    if index == 3 {
        return binding.moe_shared_scalar(weights).map_err(binding_error);
    }
    let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
    Ok(binding
        .moe_expert_block(
            weights,
            MoeExpertSelection::Shared,
            roles[index],
            crate::model_binding::weight_binding::MoeRows { first: 0, count: key.rows },
        )
        .map_err(binding_error)?
        .into_bytes())
}
