//! Closed original-kernel resident expert pipeline and genuine packet handoff.
use super::project_group_direct_fn::{DirectGroup, DownProjection, RefusalReplay};
use super::project_group_shared_fns::{down_format, gate_up_format, packet_targets};
use super::project_group_source_consumers_fn::check_source_members;
use super::*;
use crate::qwen_forward::moe_weight_cache::TripletLoanRequest;
use leleka_cuda_driver::{RoutedResidentOutputs, RoutedResidentQueue, RoutedResidentRefusal, RoutedResidentWeights};

#[allow(clippy::too_many_arguments)]
pub(super) fn project_group_packets<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
    ephemeral_slot: Option<usize>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, PacketGroupMembers { rows, pairs, origins }, packets)?;
    cache.validate(binding, context)?;
    if !uses_adaptive(cache) || !use_direct_packets(cache) {
        return Err(Error::IdentityMismatch);
    }
    let queue_owner = cache.routed_resident_owner(binding, context)?;
    let output_owner = cache.routed_output_owner(binding, context)?;
    let run = QueueRun::for_pairs(context, binding, rows, pairs, scope, origins, prepared)?;
    let operation = output_owner.with_outputs(context, pairs.len(), |outputs| {
        run.in_source(cache, &queue_owner, ephemeral_slot, outputs, cancelled, actual, packets)
    });
    scope.record(&operation);
    let health = cache.validate(binding, context);
    operation.and(health)
}

/// One resident-queue group: the shared group identity, its prepared columns and the three kernel formats.
struct QueueRun<'a, 'ctx> {
    group: DirectGroup<'a, 'ctx>,
    members: Vec<(&'a MoeExpertWeights, usize)>,
    refs: Vec<&'a RoutedGateUpQ8<'a>>,
    selections: Vec<DownSelection>,
    gu_formats: [RoutedFormat; 2],
    down_kind: MoeMatrixKind,
    down_format: RoutedFormat,
}

impl<'a, 'ctx> QueueRun<'a, 'ctx> {
    fn for_pairs(
        context: &'ctx Context<'ctx>,
        binding: &'a ModelBinding,
        rows: &'a [ChunkFfnRow],
        pairs: &'a [Pair],
        scope: &'a DownScope<'ctx>,
        origins: &'a [Rc<DownOrigin>],
        prepared: &'a [RoutedGateUpQ8<'a>],
    ) -> Result<Self> {
        let first = pairs[0];
        let weights = &rows[first.row].row().weights;
        let selection = MoeExpertSelection::Routed { slot: first.slot };
        Self::new(DirectGroup { context, binding, rows, pairs, scope, origins, weights, selection }, prepared)
    }

    fn new(group: DirectGroup<'a, 'ctx>, prepared: &'a [RoutedGateUpQ8<'a>]) -> Result<Self> {
        let (weights, selection, pairs) = (group.weights, group.selection, group.pairs);
        let gu_formats = [
            gate_up_format(weights, selection, MoeMatrixRole::Gate)?,
            gate_up_format(weights, selection, MoeMatrixRole::Up)?,
        ];
        let down_kind = weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
        let down_format = down_format(down_kind)?;
        let (mut members, mut refs, mut selections) = (Vec::new(), Vec::new(), Vec::new());
        members.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        refs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        selections.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            members.push((&group.rows[pair.row].row().weights, pair.slot));
            refs.push(prepared.get(pair.row).ok_or(Error::IdentityMismatch)?);
            selections.push(DownSelection::Routed(pair.slot));
        }
        Ok(Self { group, members, refs, selections, gu_formats, down_kind, down_format })
    }

    /// Every grouped member must name the same actual whole expert triplet; the source stays open for the
    /// resident compose and the packet copy.
    #[allow(clippy::too_many_arguments)]
    fn in_source<'c>(
        &self,
        cache: &MoeWeightCache<'c>,
        queue_owner: &Rc<crate::qwen_forward::moe_weight_cache::RoutedResidentOwner<'c>>,
        ephemeral_slot: Option<usize>,
        outputs: [&mut DeviceBuffer<'c>; 4],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
    ) -> Result<()> {
        let binding = self.group.binding;
        binding.with_moe_routed_source(&self.members, binding_error, |source| {
            check_source_members(source, self.group.pairs.len())?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.dispatch(cache, queue_owner, ephemeral_slot, outputs, cancelled, actual, packets, source)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch<'c>(
        &self,
        cache: &MoeWeightCache<'c>,
        queue_owner: &Rc<crate::qwen_forward::moe_weight_cache::RoutedResidentOwner<'c>>,
        ephemeral_slot: Option<usize>,
        outputs: [&mut DeviceBuffer<'c>; 4],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
    ) -> Result<()> {
        // Fresh per loan; set only when the real cancelled closure answers true inside the callback.
        let cancel_observed = std::cell::Cell::new(false);
        let mut observed_cancel = crate::qwen_forward::moe_weight_cache::observe_cancel(&cancel_observed, cancelled);
        let consume =
            |raw: [&DeviceBuffer<'_>; 3],
             health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
             source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>| {
                queue_owner.with_queue(|queue| {
                    self.compose_copy(queue, raw, outputs, &mut observed_cancel, actual, packets, health, source)
                })
            };
        match ephemeral_slot {
            Some(slot) => {
                let loan = TripletLoanRequest { binding: self.group.binding, member: 0, slot };
                cache.with_ephemeral_triplet_routed_source(loan, source, &cancel_observed, consume)
            }
            None => cache.with_adaptive_triplet_routed_source(self.group.binding, source, 0, consume),
        }
    }

    /// Compose the resident kernels; a numerical refusal replays in row order, otherwise the Down columns are
    /// copied into the packets.
    #[allow(clippy::too_many_arguments)]
    fn compose_copy<'c>(
        &self,
        queue: &mut RoutedResidentQueue<'c>,
        raw: [&DeviceBuffer<'_>; 3],
        outputs: [&mut DeviceBuffer<'c>; 4],
        observed_cancel: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
    ) -> Result<()> {
        let weights = self.resident_weights(raw);
        let [gate, up, hidden, down] = outputs;
        let complete = queue
            .compose(weights, &self.refs, RoutedResidentOutputs { gate, up, hidden, down })
            .map_err(driver_error)?;
        match complete.numerical_refusal() {
            Some(RoutedResidentRefusal::DownQuant) => {
                return self.down_refusal(complete.completed_hidden(), raw[2], observed_cancel);
            }
            Some(_) => return Err(Error::NonFinite),
            None => {}
        }
        let down_source = complete.completed_down().ok_or(Error::IdentityMismatch)?;
        if observed_cancel() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.copy_down(down_source, observed_cancel, actual, packets, health, source)
    }

    fn resident_weights<'w, 'b>(&self, raw: [&'w DeviceBuffer<'b>; 3]) -> RoutedResidentWeights<'w, 'b> {
        let (gu_formats, down_format) = (self.gu_formats, self.down_format);
        RoutedResidentWeights { gate: raw[0], up: raw[1], down: raw[2], gu_formats, down_format }
    }

    fn down_refusal(
        &self,
        hidden: Option<&DeviceBuffer<'_>>,
        down: &DeviceBuffer<'_>,
        observed_cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let values = download_f32(hidden.ok_or(Error::IdentityMismatch)?, self.group.pairs.len() * FF)?;
        let matrix = CachedMoeMatrix::Raw(down);
        let (context, scope) = (self.group.context, self.group.scope);
        let projection = DownProjection { kind: self.down_kind, format: self.down_format, matrix };
        let replay = RefusalReplay { hidden_values: &values, selections: &self.selections };
        ordered_down_refusal(context, projection, replay, scope, observed_cancel)
    }

    fn copy_down(
        &self,
        down_source: &DeviceBuffer<'_>,
        observed_cancel: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
    ) -> Result<()> {
        let group = &self.group;
        let (context, binding, pairs) = (group.context, group.binding, group.pairs);
        let members = PacketGroupMembers { rows: group.rows, pairs, origins: group.origins };
        validate_packet_pairs(actual, binding, members, packets)?;
        let mut targets = packet_targets(pairs, packets)?;
        super::super::moe_down::ResidentPackedDown::copy_group_with(group.scope, &mut targets, |copies| {
            context.copy_routed_down_columns_to_slots(down_source, pairs.len(), copies).map_err(driver_error)?;
            if observed_cancel() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            source.finish().map_err(binding_error)?;
            health.validate(binding, context)?;
            group.validate_completed_rows(actual)
        })
    }
}
