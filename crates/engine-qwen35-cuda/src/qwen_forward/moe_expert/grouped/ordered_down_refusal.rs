//! Refusal and finish rules shared by the direct packet groups: replay of a numerical Q8 refusal in original row
//! order, packet and pair validation against the row origins, and the shared-expert finish. A later column's
//! quantizer refusal must not overtake an earlier column's Down NonFinite, so the refusal is replayed ascending;
//! every packet is closed whatever the first failure was.

#[cfg(all(test, target_arch = "x86_64"))]
use super::direct_gpu;
use super::finish_shared_with::RowTail;
use super::packet_run_project_group_direct::{DownProjection, RefusalReplay};
use super::{
    ActualSlotPacket, ChunkFfnRow, Context, DeviceBuffer, DownOrigin, DownScope, DownSelection, Error, FF, K,
    MatrixDims, ModelBinding, MoeWeightCache, N, PackedDown, Pair, QwenChunkTxn, Rc, Result, SharedTailRow, Stage,
    finish_shared_with, launch_cached_projection,
};

pub(super) fn ordered_down_refusal(
    context: &Context<'_>,
    projection: DownProjection<'_>,
    replay: RefusalReplay<'_>,
    scope: &DownScope<'_>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let RefusalReplay { hidden_values: hidden, selections } = replay;
    if hidden.len() != selections.len() * FF {
        return Err(Error::IdentityMismatch);
    }
    for (values, selection) in hidden.as_chunks::<FF>().0.iter().zip(selections) {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        replay_selection(context, projection, values, *selection, scope)?;
    }
    // A native failing status with every scalar column valid is an internal
    // inconsistency, never permission to publish candidate output.
    Err(Error::CudaExecution)
}
/// One column of the ordered replay: upload its hidden values, project, and close both owners.
fn replay_selection(
    context: &Context<'_>,
    projection: DownProjection<'_>,
    values: &[f32; FF],
    selection: DownSelection,
    scope: &DownScope<'_>,
) -> Result<()> {
    let DownProjection { kind, matrix, .. } = projection;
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
/// The chunk rows, the row/slot pairs of one expert group and each row's Down origin: what the validation of a
/// group's packets reads besides the binding and the packets themselves.
#[derive(Clone, Copy)]
pub(super) struct PacketGroupMembers<'a> {
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) pairs: &'a [Pair],
    pub(super) origins: &'a [Rc<DownOrigin>],
}
pub(super) fn validate_packet_pairs(
    actual: &QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    members: PacketGroupMembers<'_>,
    packets: &[ActualSlotPacket<'_>],
) -> Result<()> {
    let PacketGroupMembers { rows, pairs, origins } = members;
    if !(1..=64).contains(&pairs.len()) || packets.len() != rows.len() || origins.len() != rows.len() {
        return Err(Error::IdentityMismatch);
    }
    if pairs.windows(2).any(|p| p[0].row >= p[1].row) {
        return Err(Error::IdentityMismatch);
    }
    for pair in pairs {
        validate_pair(actual, binding, members, pair, packets)?;
    }
    Ok(())
}

fn validate_pair(
    actual: &QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    members: PacketGroupMembers<'_>,
    pair: &Pair,
    packets: &[ActualSlotPacket<'_>],
) -> Result<()> {
    let PacketGroupMembers { rows, origins, .. } = members;
    if pair.row >= rows.len() || pair.slot >= K {
        return Err(Error::IdentityMismatch);
    }
    let row = rows[pair.row].row();
    let identity = row.route.identity();
    actual.validate_ffn_row(actual.micro_row_index(pair.row)?, identity.layer(), &rows[pair.row])?;
    row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
    packets[pair.row].validate(&origins[pair.row], binding, identity)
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
pub(super) fn finish_shared<'ctx>(
    tail: RowTail<'_, 'ctx, '_>,
    cache: &mut MoeWeightCache<'_>,
    packed: &PackedDown<'ctx>,
) -> Result<Box<[f32]>> {
    let scope = tail.scope;
    if use_shared_tail(cache) {
        return packed.with_completed(scope, |packet| finish_shared_queued(tail, cache, packet));
    }
    finish_shared_with(tail, cache, |weights, scaled| packed.combine(scope, weights, scaled))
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
pub(super) fn finish_shared_queued(
    tail: RowTail<'_, '_, '_>,
    cache: &mut MoeWeightCache<'_>,
    packet: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let RowTail { context, binding, row, activation, scope, origin } = tail;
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
