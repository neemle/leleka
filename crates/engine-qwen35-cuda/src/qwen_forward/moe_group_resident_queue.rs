//! Closed original-kernel resident expert pipeline and genuine packet handoff.
use super::*;
use leleka_cuda_driver::{RoutedResidentRefusal, RoutedResidentWeights};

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
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    cache.validate(binding, context)?;
    if !uses_adaptive(cache) || !use_direct_packets(cache) {
        return Err(Error::IdentityMismatch);
    }
    let queue_owner = cache.routed_resident_owner(binding, context)?;
    let output_owner = cache.routed_output_owner(binding, context)?;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    let gu = |role| match weights.kind(selection, role).map_err(binding_error)? {
        MoeMatrixKind::Iq3Xxs => Ok(RoutedFormat::IQ3_XXS),
        MoeMatrixKind::Iq2S => Ok(RoutedFormat::IQ2_S),
        MoeMatrixKind::Iq3S => Ok(RoutedFormat::IQ3_S),
        MoeMatrixKind::RoutedIq4Xs => Ok(RoutedFormat::IQ4_XS),
        _ => Err(Error::Unsupported(Stage::MoeExpert)),
    };
    let gu_formats = [gu(MoeMatrixRole::Gate)?, gu(MoeMatrixRole::Up)?];
    let down_kind = weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
    let down_format = match down_kind {
        MoeMatrixKind::RoutedIq4Nl => RoutedFormat::IQ4_NL,
        MoeMatrixKind::Q2_0 => RoutedFormat::Q2_0,
        _ => return Err(Error::Unsupported(Stage::MoeExpert)),
    };
    let mut members = Vec::new();
    let mut refs = Vec::new();
    let mut selections = Vec::new();
    members.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    refs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    selections.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    for pair in pairs {
        members.push((&rows[pair.row].row().weights, pair.slot));
        refs.push(prepared.get(pair.row).ok_or(Error::IdentityMismatch)?);
        selections.push(DownSelection::Routed(pair.slot));
    }
    let operation = output_owner.with_outputs(context, pairs.len(), |[gate, up, hidden, down]| {
        binding.with_moe_routed_source(&members, binding_error, |source| {
            // Every grouped member must name the same actual whole expert triplet.
            for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
                let key = source.descriptor(0, role).map_err(binding_error)?;
                for member in 1..pairs.len() {
                    if source.descriptor(member, role).map_err(binding_error)? != key {
                        return Err(Error::IdentityMismatch);
                    }
                }
            }
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            // Fresh per loan; set only when the real cancelled closure answers true inside the callback.
            let cancel_observed = std::cell::Cell::new(false);
            let mut observed_cancel =
                crate::qwen_forward::moe_weight_cache::observe_cancel(&cancel_observed, cancelled);
            let consume =
                |raw: [&DeviceBuffer<'_>; 3],
                 health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
                 source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>| {
                    queue_owner.with_queue(|queue| {
                        let complete = queue
                            .compose(
                                RoutedResidentWeights {
                                    gate: raw[0],
                                    up: raw[1],
                                    down: raw[2],
                                    gu_formats,
                                    down_format,
                                },
                                &refs,
                                gate,
                                up,
                                hidden,
                                down,
                            )
                            .map_err(driver_error)?;
                        match complete.numerical_refusal() {
                            Some(RoutedResidentRefusal::DownQuant) => {
                                let values = download_f32(
                                    complete.completed_hidden().ok_or(Error::IdentityMismatch)?,
                                    pairs.len() * FF,
                                )?;
                                return ordered_down_refusal(
                                    context,
                                    down_kind,
                                    CachedMoeMatrix::Raw(raw[2]),
                                    &values,
                                    &selections,
                                    scope,
                                    &mut observed_cancel,
                                );
                            }
                            Some(_) => return Err(Error::NonFinite),
                            None => {}
                        }
                        let down_source = complete.completed_down().ok_or(Error::IdentityMismatch)?;
                        if observed_cancel() {
                            return Err(Error::Unsupported(Stage::Executor));
                        }
                        validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
                        let mut targets = Vec::new();
                        targets.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
                        let mut next = 0;
                        for (row, packet) in packets.iter_mut().enumerate() {
                            if next < pairs.len() && pairs[next].row == row {
                                targets.push((&mut packet.packet, pairs[next].slot));
                                next += 1;
                            }
                        }
                        if next != pairs.len() {
                            return Err(Error::IdentityMismatch);
                        }
                        super::super::moe_down::ResidentPackedDown::copy_group_with(scope, &mut targets, |copies| {
                            context
                                .copy_routed_down_columns_to_slots(down_source, pairs.len(), copies)
                                .map_err(driver_error)?;
                            if observed_cancel() {
                                return Err(Error::Unsupported(Stage::Executor));
                            }
                            source.finish().map_err(binding_error)?;
                            health.validate(binding, context)?;
                            for pair in pairs {
                                actual.validate_ffn_row(
                                    actual.micro_row_index(pair.row)?,
                                    rows[pair.row].row().route.identity().layer(),
                                    &rows[pair.row],
                                )?;
                                let row = rows[pair.row].row();
                                let id = row.route.identity();
                                row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
                                if !origins[pair.row].binding.matches(&binding.identity())
                                    || origins[pair.row].identity != id
                                {
                                    return Err(Error::IdentityMismatch);
                                }
                            }
                            Ok(())
                        })
                    })
                };
            match ephemeral_slot {
                Some(slot) => {
                    cache.with_ephemeral_triplet_routed_source(binding, source, 0, slot, &cancel_observed, consume)
                }
                None => cache.with_adaptive_triplet_routed_source(binding, source, 0, consume),
            }
        })
    });
    scope.record(&operation);
    let health = cache.validate(binding, context);
    operation.and(health)
}
