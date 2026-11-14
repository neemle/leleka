//! Helpers shared by the resident, direct and source Down groups (STRA-338 size: extract-method only).

use super::{
    ActualSlotPacket, CachedMoeMatrix, ChunkFfnRow, Context, DeviceBuffer, DownColumns, DownScope, DriverError, Error,
    FF, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole, Pair, Result, RoutedFormat,
    RoutedGateUpQ8, Stage, TransportBuffer, binding_error, driver_error, dual_routed_format,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;

/// All three native matrix descriptors must match across the group's pairs.
pub(super) fn check_group_descriptors(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
) -> Result<()> {
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = binding.moe_weight_descriptor(weights, selection, role).map_err(binding_error)?;
        for pair in pairs {
            let other = binding
                .moe_weight_descriptor(
                    &rows[pair.row].row().weights,
                    MoeExpertSelection::Routed { slot: pair.slot },
                    role,
                )
                .map_err(binding_error)?;
            if original != other {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    Ok(())
}

pub(super) fn gate_up_format(
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
) -> Result<RoutedFormat> {
    Ok(match weights.kind(selection, role).map_err(binding_error)? {
        MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
        MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
        MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
        MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
        _ => return Err(Error::Unsupported(Stage::MoeExpert)),
    })
}

pub(super) fn down_format(kind: MoeMatrixKind) -> Result<RoutedFormat> {
    Ok(match kind {
        MoeMatrixKind::RoutedIq4Nl => RoutedFormat::IQ4_NL,
        MoeMatrixKind::Q2_0 => RoutedFormat::Q2_0,
        _ => return Err(Error::Unsupported(Stage::MoeExpert)),
    })
}

/// One mutable packet loan per pair; the private grouping has one pair per actual row in ascending row order.
pub(super) fn packet_targets<'p, 'ctx>(
    pairs: &[Pair],
    packets: &'p mut [ActualSlotPacket<'ctx>],
) -> Result<Vec<(&'p mut super::super::moe_down::ResidentPackedDown<'ctx>, usize)>> {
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
    Ok(targets)
}

/// The finished Gate and Up transport buffers of a group, which the SwiGLU reads.
#[derive(Clone, Copy)]
pub(super) struct GateUpColumns<'a, 'ctx> {
    pub(super) gate: &'a Option<TransportBuffer<'ctx>>,
    pub(super) up: &'a Option<TransportBuffer<'ctx>>,
}

/// Allocate the Hidden columns and run the SwiGLU of the finished Gate and Up columns into them.
pub(super) fn swiglu_into_hidden<'ctx>(
    context: &Context<'ctx>,
    scope: &DownScope<'ctx>,
    gate_up: GateUpColumns<'_, 'ctx>,
    hidden: &mut Option<TransportBuffer<'ctx>>,
    columns: usize,
) -> Result<()> {
    *hidden = Some(scope.allocate(columns * FF * 4)?);
    context
        .moe_swiglu_columns(
            gate_up.gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            gate_up.up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            hidden.as_mut().ok_or(Error::IdentityMismatch)?.buffer_mut()?,
            columns,
        )
        .map_err(driver_error)
}

pub(super) fn hidden_buffer<'b, 'ctx>(hidden: &'b Option<TransportBuffer<'ctx>>) -> Result<&'b DeviceBuffer<'ctx>> {
    hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()
}

/// Close the group's buffers (Hidden, Up, Gate); the first failure is kept and every buffer is closed.
pub(super) fn close_group_buffers(
    hidden: Option<TransportBuffer<'_>>,
    up: Option<TransportBuffer<'_>>,
    gate: Option<TransportBuffer<'_>>,
) -> Result<()> {
    let mut cleanup = Ok(());
    for owner in hidden.into_iter().chain(up).chain(gate) {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
}

/// Gate/Up launch on the immutable matrix loan outside the actor workspace.
pub(super) fn gate_up_plain(
    context: &Context<'_>,
    matrix: CachedMoeMatrix<'_, '_>,
    refs: &[&RoutedGateUpQ8<'_>],
    grouped: &mut TransportBuffer<'_>,
    format: RoutedFormat,
) -> Result<()> {
    match matrix {
        CachedMoeMatrix::Raw(raw) => context.project_routed_gate_up_columns(raw, refs, grouped.buffer_mut()?, format),
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != format {
                return Err(Error::IdentityMismatch);
            }
            owner.native_gate_up_columns(refs, grouped.buffer_mut()?)
        }
    }
    .map_err(driver_error)
}

/// Reserve and collect the prepared Q8 owners of the group's rows, in pair order.
pub(super) fn prepared_refs<'p, 'q>(
    pairs: &[Pair],
    prepared: &'p [RoutedGateUpQ8<'q>],
) -> Result<Vec<&'p RoutedGateUpQ8<'q>>> {
    let mut refs = Vec::new();
    refs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    for pair in pairs {
        refs.push(&prepared[pair.row]);
    }
    Ok(refs)
}

/// Down launch on the actor workspace; the driver result is returned for `down_outcome`.
pub(super) fn launch_down_in_workspace<'ctx>(
    workspace: &mut leleka_cuda_driver::RoutedGroupWorkspace<'ctx>,
    matrix: CachedMoeMatrix<'_, '_>,
    input: &DeviceBuffer<'ctx>,
    out: &mut DeviceBuffer<'ctx>,
    columns: DownColumns,
) -> Result<std::result::Result<(), DriverError>> {
    let DownColumns { total: columns, format } = columns;
    Ok(match matrix {
        CachedMoeMatrix::Raw(raw) => {
            workspace.project_down_columns(raw, input, out, leleka_cuda_driver::RoutedDownShape { columns, format })
        }
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != format {
                return Err(Error::IdentityMismatch);
            }
            owner.native_down_columns_in(workspace, input, u32::try_from(columns).map_err(|_| Error::Overflow)?, out)
        }
    })
}

/// Down launch on the group's context; the driver result is returned for `down_outcome`.
pub(super) fn launch_down_plain<'ctx>(
    context: &Context<'ctx>,
    matrix: CachedMoeMatrix<'_, '_>,
    input: &DeviceBuffer<'ctx>,
    out: &mut DeviceBuffer<'ctx>,
    columns: DownColumns,
) -> Result<std::result::Result<(), DriverError>> {
    let DownColumns { total, format } = columns;
    Ok(match matrix {
        CachedMoeMatrix::Raw(raw) => context.project_routed_down_columns(raw, input, out, columns),
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != format {
                return Err(Error::IdentityMismatch);
            }
            owner.native_down_columns(input, u32::try_from(total).map_err(|_| Error::Overflow)?, out)
        }
    })
}

/// A numerical Q8 refusal runs the ordered replay; every other driver error maps through `driver_error`.
pub(super) fn down_outcome(
    result: std::result::Result<(), DriverError>,
    refusal: impl FnOnce() -> Result<()>,
) -> Result<()> {
    match result {
        Ok(()) => Ok(()),
        Err(DriverError::InvalidQ8Activation) => refusal(),
        Err(error) => Err(driver_error(error)),
    }
}

/// The Down matrix kind of the group's expert and its routed format.
pub(super) fn down_kind_format(
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
) -> Result<(MoeMatrixKind, RoutedFormat)> {
    let kind = weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
    Ok((kind, down_format(kind)?))
}
