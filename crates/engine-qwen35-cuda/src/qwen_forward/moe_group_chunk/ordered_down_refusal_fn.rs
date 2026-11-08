//! Moved out of the parent module by STRA-338: fn ordered_down_refusal, fn use_direct_packets, fn
//! validate_packet_pairs, fn execute_direct_packets, fn finish_shared, fn use_shared_tail ....

#[allow(unused_imports)]
use super::direct_packets_fns::PacketRun;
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
        replay_selection(context, kind, matrix, values, *selection, scope)?;
    }
    // A native failing status with every scalar column valid is an internal
    // inconsistency, never permission to publish candidate output.
    Err(Error::CudaExecution)
}
/// One column of the ordered replay: upload its hidden values, project, and close both owners.
fn replay_selection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: CachedMoeMatrix<'_, '_>,
    values: &[f32; FF],
    selection: DownSelection,
    scope: &DownScope<'_>,
) -> Result<()> {
    let activation = scope.upload(values)?;
    let result = scope.project(selection, |out| {
        launch_cached_projection(context, MatrixDims { kind, rows: N, columns: FF }, matrix, activation.buffer()?, out)
    });
    let close_activation = activation.close();
    match result {
        Err(primary) => {
            let _ = close_activation;
            Err(primary)
        }
        Ok(actual) => {
            let close_output = actual.close();
            close_activation?;
            close_output
        }
    }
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
    if !(1..=64).contains(&pairs.len()) || packets.len() != rows.len() || origins.len() != rows.len() {
        return Err(Error::IdentityMismatch);
    }
    if pairs.windows(2).any(|p| p[0].row >= p[1].row) {
        return Err(Error::IdentityMismatch);
    }
    for pair in pairs {
        validate_pair(actual, binding, rows, pair, origins, packets)?;
    }
    Ok(())
}

fn validate_pair(
    actual: &QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pair: &Pair,
    origins: &[Rc<DownOrigin>],
    packets: &[ActualSlotPacket<'_>],
) -> Result<()> {
    if pair.row >= rows.len() || pair.slot >= K {
        return Err(Error::IdentityMismatch);
    }
    let row = rows[pair.row].row();
    let identity = row.route.identity();
    actual.validate_ffn_row(actual.micro_row_index(pair.row)?, identity.layer(), &rows[pair.row])?;
    row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
    packets[pair.row].validate(&origins[pair.row], binding, identity)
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
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
        prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    >,
) -> Result<Vec<ExpertReady>> {
    let run = PacketRun {
        context,
        binding,
        rows,
        scope,
        origins,
        activations,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        native,
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        marker: std::marker::PhantomData,
    };
    run.execute(groups, cache, prepared, cancelled, actual)
}

/// Close every packet; the first failure is kept and every packet is closed.
pub(super) fn close_packets(packets: Vec<ActualSlotPacket<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for actual in packets {
        let next = actual.packet.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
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
    let result = cache.compose_target_shared_tail(
        binding,
        context,
        SharedTailRow { weights: &row.weights, identity },
        crate::qwen_forward::shared_expert_workspace::SharedTailInputs { activation, packed: packet, route: &route },
    );
    scope.record(&result);
    let values = result?;
    row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
    Ok(values)
}
