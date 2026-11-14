//! Closed original-kernel resident expert pipeline and genuine packet handoff.
use super::adaptive_packets::PacketWave;
use super::packet_run_project_group_direct::{DirectGroup, DirectRun, DownProjection, RefusalReplay};
use super::project_group_shared_fns::{down_format, gate_up_format, packet_targets};
use super::project_group_source_consumers::{SourceTail, check_source_members};
use super::{
    CachedMoeMatrix, DeviceBuffer, DownSelection, Error, FF, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind,
    MoeMatrixRole, MoeWeightCache, PacketGroupMembers, Pair, Rc, Result, RoutedFormat, RoutedGateUpQ8, Stage,
    binding_error, download_f32, driver_error, ordered_down_refusal, use_direct_packets, uses_adaptive,
    validate_packet_pairs,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
use crate::model_binding::qwen4exp_input::MoeRoutedSourceScope;
use crate::qwen_forward::moe_weight_cache::{RoutedResidentOwner, RoutedSourceHealth, TripletLoanRequest};
use leleka_cuda_driver::{RoutedResidentOutputs, RoutedResidentQueue, RoutedResidentRefusal, RoutedResidentWeights};

/// Projects one expert group of a packet wave through the resident queue into the row packets.
pub(super) fn project_group_packets<'ctx>(
    wave: PacketWave<'_, 'ctx>,
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
    ephemeral_slot: Option<usize>,
) -> Result<()> {
    let PacketWave { context, binding, rows, scope, origins, .. } = wave;
    let DirectRun { actual, packets, cancelled } = run;
    validate_packet_pairs(actual, binding, PacketGroupMembers { rows, pairs, origins }, packets)?;
    cache.validate(binding, context)?;
    if !uses_adaptive(cache) || !use_direct_packets(cache) {
        return Err(Error::IdentityMismatch);
    }
    let queue_owner = cache.routed_resident_owner(binding, context)?;
    let output_owner = cache.routed_output_owner(binding, context)?;
    let queue_run = QueueRun::for_pairs(wave, pairs)?;
    let operation = output_owner.with_outputs(context, pairs.len(), |outputs| {
        let experts = ResidentExperts { cache: &*cache, queue_owner: &queue_owner, ephemeral_slot };
        queue_run.in_source(experts, outputs, DirectRun { actual, packets, cancelled })
    });
    scope.record(&operation);
    let health = cache.validate(binding, context);
    operation.and(health)
}

/// Where the experts of one resident group come from: the weight cache, its resident queue owner and, for a staged
/// miss, the ephemeral slot that holds it.
struct ResidentExperts<'a, 'c> {
    cache: &'a MoeWeightCache<'c>,
    queue_owner: &'a Rc<RoutedResidentOwner<'c>>,
    ephemeral_slot: Option<usize>,
}

/// The resident queue, the three raw weight buffers and the four output buffers one group is composed on.
struct ResidentCompose<'q, 'w, 'b, 'c> {
    queue: &'q mut RoutedResidentQueue<'c>,
    raw: [&'w DeviceBuffer<'b>; 3],
    outputs: [&'q mut DeviceBuffer<'c>; 4],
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
    fn for_pairs(wave: PacketWave<'a, 'ctx>, pairs: &'a [Pair]) -> Result<Self> {
        let PacketWave { context, binding, rows, prepared, scope, origins } = wave;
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
    fn in_source<'c>(
        &self,
        experts: ResidentExperts<'_, 'c>,
        outputs: [&mut DeviceBuffer<'c>; 4],
        mut run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<()> {
        let binding = self.group.binding;
        binding.with_moe_routed_source(&self.members, binding_error, |source| {
            check_source_members(source, self.group.pairs.len())?;
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.dispatch(experts, outputs, run, source)
        })
    }

    fn dispatch<'c>(
        &self,
        experts: ResidentExperts<'_, 'c>,
        outputs: [&mut DeviceBuffer<'c>; 4],
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        source: &mut MoeRoutedSourceScope<'_, '_>,
    ) -> Result<()> {
        let ResidentExperts { cache, queue_owner, ephemeral_slot } = experts;
        let DirectRun { actual, packets, cancelled } = run;
        // Fresh per loan; set only when the real cancelled closure answers true inside the callback.
        let cancel_observed = std::cell::Cell::new(false);
        let mut observed_cancel = crate::qwen_forward::moe_weight_cache::observe_cancel(&cancel_observed, cancelled);
        let consume = |raw: [&DeviceBuffer<'_>; 3],
                       health: &RoutedSourceHealth<'_, '_>,
                       source: &mut MoeRoutedSourceScope<'_, '_>| {
            queue_owner.with_queue(|queue| {
                let compose = ResidentCompose { queue, raw, outputs };
                let observed = DirectRun { actual, packets, cancelled: &mut observed_cancel };
                self.compose_copy(compose, observed, SourceTail { health, source })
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
    fn compose_copy<'c>(
        &self,
        compose: ResidentCompose<'_, '_, '_, 'c>,
        mut run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        tail: SourceTail<'_, '_, '_, '_>,
    ) -> Result<()> {
        let ResidentCompose { queue, raw, outputs } = compose;
        let weights = self.resident_weights(raw);
        let [gate, up, hidden, down] = outputs;
        let complete = queue
            .compose(weights, &self.refs, RoutedResidentOutputs { gate, up, hidden, down })
            .map_err(driver_error)?;
        match complete.numerical_refusal() {
            Some(RoutedResidentRefusal::DownQuant) => {
                return self.down_refusal(complete.completed_hidden(), raw[2], &mut *run.cancelled);
            }
            Some(_) => return Err(Error::NonFinite),
            None => {}
        }
        let down_source = complete.completed_down().ok_or(Error::IdentityMismatch)?;
        if (run.cancelled)() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.copy_down(down_source, run, tail)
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
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        tail: SourceTail<'_, '_, '_, '_>,
    ) -> Result<()> {
        let DirectRun { actual, packets, cancelled: observed_cancel } = run;
        let SourceTail { health, source } = tail;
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
