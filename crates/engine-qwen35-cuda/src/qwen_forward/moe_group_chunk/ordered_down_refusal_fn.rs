//! Moved out of the parent module by STRA-338: fn ordered_down_refusal, fn use_direct_packets, fn validate_packet_pairs, fn execute_direct_packets, fn finish_shared, fn use_shared_tail ....

#[allow(unused_imports)]
use super::*;

pub(super) fn ordered_down_refusal(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: CachedMoeMatrix<'_, '_>,
    hidden: &[f32],
    selections: &[DownSelection],
    scope: &DownScope<'_>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    if hidden.len() != selections.len() * FF {
        return Err(Error::IdentityMismatch);
    }
    for (values, selection) in hidden.as_chunks::<FF>().0.iter().zip(selections) {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let activation = scope.upload(values)?;
        let result = scope.project(*selection, |out| {
            launch_cached_projection(context, kind, matrix, activation.buffer()?, out, N, FF)
        });
        let close_activation = activation.close();
        match result {
            Err(primary) => {
                let _ = close_activation;
                return Err(primary);
            }
            Ok(actual) => {
                let close_output = actual.close();
                close_activation?;
                close_output?;
            }
        }
    }
    // A native failing status with every scalar column valid is an internal
    // inconsistency, never permission to publish candidate output.
    Err(Error::CudaExecution)
}
pub(super) fn use_direct_packets(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        if crate::qwen_forward::oracle_capture::enabled() || crate::qwen_forward::layer0_mmq_observation::enabled() {
            return false;
        }
        direct_gpu::policy(cache.uses_direct_native_down_packets())
    }
    #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    cache.uses_direct_native_down_packets()
}
pub(super) fn validate_packet_pairs(
    actual: &QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    origins: &[Rc<DownOrigin>],
    packets: &[ActualSlotPacket<'_>],
) -> Result<()> {
    if !(1..=64).contains(&pairs.len())
        || packets.len() != rows.len()
        || origins.len() != rows.len()
        || pairs.windows(2).any(|p| p[0].row >= p[1].row)
    {
        return Err(Error::IdentityMismatch);
    }
    for pair in pairs {
        if pair.row >= rows.len() || pair.slot >= K {
            return Err(Error::IdentityMismatch);
        }
        let row = rows[pair.row].row();
        let identity = row.route.identity();
        actual.validate_ffn_row(actual.micro_row_index(pair.row)?, identity.layer(), &rows[pair.row])?;
        row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
        packets[pair.row].validate(&origins[pair.row], binding, identity)?;
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_direct_packets<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'ctx>,
    prepared: &[RoutedGateUpQ8<'_>],
    activations: &[TransportBuffer<'ctx>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, 'ctx>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] mut native: Option<
        prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    >,
) -> Result<Vec<ExpertReady>> {
    let mut packets = Vec::new();
    packets.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    let operation = (|| {
        for (index, row) in rows.iter().enumerate() {
            let identity = row.row().route.identity();
            row.row().validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
            packets.push(ActualSlotPacket {
                origin: Rc::clone(&origins[index]),
                packet: super::super::moe_down::ResidentPackedDown::new(scope)?,
            });
        }
        let adaptive = uses_adaptive(cache);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if adaptive {
            adaptive_packets::project_adaptive_packets(
                context,
                binding,
                rows,
                groups,
                cache,
                prepared,
                scope,
                origins,
                &mut packets,
                cancelled,
                actual,
            )?;
        }
        for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            project_group_source_fenced(
                context,
                binding,
                rows,
                pairs,
                cache,
                prepared,
                scope,
                origins,
                &mut packets,
                cancelled,
                actual,
            )?;
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            project_group_direct(
                context,
                binding,
                rows,
                pairs,
                cache,
                prepared,
                scope,
                origins,
                &mut packets,
                cancelled,
                actual,
            )?;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(finish) = native.as_mut() {
            let layer = rows[0].row().route.identity().layer();
            let mut refs = Vec::new();
            refs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
            for (index, packet) in packets.iter().enumerate() {
                actual.validate_ffn_row(actual.micro_row_index(index)?, layer, &rows[index])?;
                packet.validate(&origins[index], binding, rows[index].row().route.identity())?;
                refs.push(&packet.packet);
            }
            return prompt_finish::finish(
                context, binding, layer, rows, actual, scope, &refs, cache, finish, cancelled,
            );
        }
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            actual.validate_ffn_row(actual.micro_row_index(index)?, row.row().route.identity().layer(), row)?;
            let row = row.row();
            let actual = &packets[index];
            actual.validate(&origins[index], binding, row.route.identity())?;
            actual.packet.complete(scope)?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            actual.packet.with_completed(scope, |packet| direct_gpu::observe_packet(packet))?;
            let values = if use_shared_tail(cache) {
                actual.packet.with_completed(scope, |packet| {
                    finish_shared_queued(
                        context,
                        binding,
                        row,
                        activations[index].buffer()?,
                        cache,
                        scope,
                        &origins[index],
                        packet,
                    )
                })?
            } else {
                finish_shared_with(
                    context,
                    binding,
                    row,
                    activations[index].buffer()?,
                    cache,
                    scope,
                    &origins[index],
                    |weights, scaled| actual.packet.combine(scope, weights, scaled),
                )?
            };
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(ExpertReady::from_completed(binding.identity(), row.route.identity(), values)?);
        }
        Ok(outputs)
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for actual in packets {
        let next = actual.packet.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and_then(|values| cleanup.map(|()| values))
}
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_shared<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    row: &PreparedMoeRow,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
    origin: &Rc<DownOrigin>,
    packed: &PackedDown<'ctx>,
) -> Result<Box<[f32]>> {
    if use_shared_tail(cache) {
        return packed.with_completed(scope, |packet| {
            finish_shared_queued(context, binding, row, activation, cache, scope, origin, packet)
        });
    }
    finish_shared_with(context, binding, row, activation, cache, scope, origin, |weights, scaled| {
        packed.combine(scope, weights, scaled)
    })
}
// Existing capture providers require their original intermediate readbacks.
// Their reference path is retained rather than emitting incomplete observations.
pub(super) fn use_shared_tail(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if crate::qwen_forward::oracle_capture::enabled() || crate::qwen_forward::layer0_mmq_observation::enabled() {
        return false;
    }
    cache.has_target_shared_tail()
}
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_shared_queued(
    context: &Context<'_>,
    binding: &ModelBinding,
    row: &PreparedMoeRow,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'_>,
    origin: &Rc<DownOrigin>,
    packet: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let identity = row.route.identity();
    row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
    if !origin.binding.matches(&binding.identity()) || origin.identity != identity {
        return Err(Error::IdentityMismatch);
    }
    let route = std::array::from_fn(|i| row.route.weights()[i].get());
    let result = cache.compose_target_shared_tail(binding, context, &row.weights, identity, activation, packet, &route);
    scope.record(&result);
    let values = result?;
    row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
    Ok(values)
}
