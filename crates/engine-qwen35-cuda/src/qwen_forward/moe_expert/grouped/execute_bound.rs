//! Entry of one chunk layer on the bound (cached-weight) path: admit and reserve device room, upload the row
//! activations, prepare their Q8 owners, run the rows, then close every owner. Decides whether the rows run as sorted
//! expert groups and opens the step-local Down scope; any failure marks the transport failed and the primary error
//! wins over cleanup errors.

use super::bound_rows::{BoundRows, DirectPacketInputs};
use super::{
    Cell, ChunkFfnLayer, ChunkFfnRow, Context, DEVICE_PEAK, DownScope, Error, ExpertReady, FF, K, ModelBinding,
    MoeExpertSelection, MoeMatrixKind, MoeMatrixRole, MoeWeightCache, N, Rc, Result, RoutedGateUpQ8, Stage,
    TransportBuffer, admit_budget, binding_error, driver_error, use_direct_packets,
};

pub(super) fn execute_bound<'ctx>(
    context: &Context<'_>,
    layer: ChunkFfnLayer<'_>,
    cache: &mut MoeWeightCache<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    direct: DirectPacketInputs<'_, '_, 'ctx, '_>,
) -> Result<Vec<ExpertReady>> {
    let (binding, rows) = (layer.binding, layer.rows);
    let context = cache.mmq_context(binding, context)?;
    let (grouped, scope, failed) = open_bound(binding, rows, cache, context)?;
    let (mut activations, mut prepared) = (reserved(rows.len())?, reserved(rows.len())?);
    let admission = upload_activations(rows, &scope, cancelled, &mut activations)
        .and_then(|()| prepare_owners(context, cancelled, &activations, &mut prepared));
    let result = admission.and_then(|()| {
        let (scope, activations, prepared) = (&scope, &activations, &prepared);
        let bound = BoundRows { context, binding, rows, scope, activations, prepared, grouped };
        bound.execute(cache, cancelled, direct)
    });
    scope.record(&result);
    finish_bound(&failed, cache, result, close_prepared(prepared), activations)
}

/// The same binding/pointer validation returns the stable actor Context. This keeps a finite-guard loan
/// independent of the immutable matrix loan. Admission, grouping mode and the Down scope follow in order.
fn open_bound<'ctx>(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
) -> Result<(bool, DownScope<'ctx>, Rc<Cell<bool>>)> {
    let extended_group = is_extended_group(cache, rows)?;
    reserve_and_admit(binding, rows, cache, context, extended_group)?;
    let grouped = grouped_mode(cache, rows, extended_group)?;
    let failed = Rc::new(Cell::new(false));
    let scope = down_scope(binding, cache, context, &failed)?;
    Ok((grouped, scope, failed))
}

/// Close the activations after the Q8 owners; any failure marks the transport as failed.
fn finish_bound(
    failed: &Rc<Cell<bool>>,
    cache: &mut MoeWeightCache<'_>,
    result: Result<Vec<ExpertReady>>,
    prepared_closed: Result<()>,
    activations: Vec<TransportBuffer<'_>>,
) -> Result<Vec<ExpertReady>> {
    let cleanup = prepared_closed.and(close_activations(activations));
    if failed.get() || cleanup.is_err() {
        cache.note_transport_failure();
    }
    result.and_then(|values| cleanup.map(|()| values))
}

/// Only validated GU21/23 rows under the explicit integer hint reserve room
/// before original admission. Default/T1/GU18/GU22 retain the old body.
fn is_extended_group(cache: &MoeWeightCache<'_>, rows: &[ChunkFfnRow]) -> Result<bool> {
    Ok(rows.len() > 1
        && cache.requires_iq3_mmq_admission()
        && matches!(
            rows[0]
                .row()
                .weights
                .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Gate)
                .map_err(binding_error)?,
            MoeMatrixKind::Iq3S | MoeMatrixKind::RoutedIq4Xs
        ))
}

fn reserve_and_admit<'ctx>(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    extended_group: bool,
) -> Result<()> {
    if extended_group || use_direct_packets(cache) {
        let transient = rows
            .len()
            .checked_mul(K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720)
            .and_then(|v| v.checked_add(DEVICE_PEAK))
            .ok_or(Error::Overflow)?;
        cache.reserve_mmq_transient(binding, context, transient)?;
    }
    // Includes all simultaneously retained original Down outputs, activations,
    // Q8 owners, one full expert group and one ordered packed destination.
    admit_budget(context.allocated_bytes(), context.budget_bytes())?;
    let extra = rows
        .len()
        .checked_mul(K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720)
        .and_then(|v| v.checked_add(DEVICE_PEAK))
        .ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(extra).is_none_or(|v| v > context.budget_bytes()) {
        return Err(Error::Unsupported(Stage::MoeExpert));
    }
    Ok(())
}

/// Whether the rows run as sorted expert groups; every row must share the Gate/Up kind and a supported Down kind.
fn grouped_mode(cache: &MoeWeightCache<'_>, rows: &[ChunkFfnRow], extended_group: bool) -> Result<bool> {
    let kind = rows[0]
        .row()
        .weights
        .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Gate)
        .map_err(binding_error)?;
    let grouped = matches!(kind, MoeMatrixKind::Iq3Xxs | MoeMatrixKind::Iq2S) || extended_group;
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let grouped = grouped || cache.uses_strata_adaptive_experts();
    for row in rows {
        for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up] {
            if row.row().weights.kind(MoeExpertSelection::Routed { slot: 0 }, role).map_err(binding_error)? != kind {
                return Err(Error::IdentityMismatch);
            }
        }
        if !matches!(
            row.row()
                .weights
                .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Down)
                .map_err(binding_error)?,
            MoeMatrixKind::RoutedIq4Nl | MoeMatrixKind::Q2_0
        ) {
            return Err(Error::Unsupported(Stage::MoeExpert));
        }
    }
    Ok(grouped)
}

fn down_scope<'ctx>(
    binding: &ModelBinding,
    cache: &mut MoeWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    failed: &Rc<Cell<bool>>,
) -> Result<DownScope<'ctx>> {
    let scope = DownScope::new(context, Rc::clone(failed));
    Ok(if use_direct_packets(cache) {
        scope
            .with_routed_finite(cache.routed_finite_owner(binding, context)?)?
            .with_routed_workspace(cache.routed_workspace_owner(binding, context)?)?
    } else {
        scope
    })
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut items = Vec::new();
    items.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    Ok(items)
}

fn upload_activations<'ctx>(
    rows: &[ChunkFfnRow],
    scope: &DownScope<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    activations: &mut Vec<TransportBuffer<'ctx>>,
) -> Result<()> {
    for row in rows {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        activations.push(scope.upload(row.row().read.ready().mixed())?);
    }
    Ok(())
}

/// Prepare the Q8 owner of every uploaded activation; the first failure stops the admission.
fn prepare_owners<'p>(
    context: &'p Context<'p>,
    cancelled: &mut impl FnMut() -> bool,
    activations: &'p [TransportBuffer<'_>],
    prepared: &mut Vec<RoutedGateUpQ8<'p>>,
) -> Result<()> {
    for activation in activations {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let next =
            activation.buffer().and_then(|buffer| context.prepare_routed_gate_up_q8(buffer).map_err(driver_error));
        match next {
            Ok(owner) => prepared.push(owner),
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn close_prepared(prepared: Vec<RoutedGateUpQ8<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for owner in prepared {
        let next = owner.close().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
}

fn close_activations(activations: Vec<TransportBuffer<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for owner in activations {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
}
