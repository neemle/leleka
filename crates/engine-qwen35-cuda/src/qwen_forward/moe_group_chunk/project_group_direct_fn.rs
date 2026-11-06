//! Moved out of the parent module by STRA-338: fn project_group_direct.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_group_direct<'ctx>(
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
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    // All three native matrix descriptors must match before a cache mutation.
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = binding
            .moe_weight_descriptor(weights, selection, role)
            .map_err(binding_error)?;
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
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation = (|| {
        let mut refs = Vec::new();
        refs.try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            refs.push(&prepared[pair.row]);
        }
        for (role, output) in [
            (MoeMatrixRole::Gate, &mut gate),
            (MoeMatrixRole::Up, &mut up),
        ] {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let format = match weights.kind(selection, role).map_err(binding_error)? {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            *output = Some(scope.allocate(pairs.len() * FF * 4)?);
            let grouped = output.as_mut().ok_or(Error::IdentityMismatch)?;
            let matrix = cache.matrix(binding, weights, selection, role)?;
            match matrix {
                CachedMoeMatrix::Raw(raw) => context.project_routed_gate_up_columns(
                    raw,
                    &refs,
                    grouped.buffer_mut()?,
                    format,
                ),
                CachedMoeMatrix::Dual(actual, owner) => {
                    if dual_routed_format(actual) != format {
                        return Err(Error::IdentityMismatch);
                    }
                    owner.native_gate_up_columns(&refs, grouped.buffer_mut()?)
                }
            }
            .map_err(driver_error)?;
            // Preserve the original finite Gate then Up stage boundary. No
            // per-column transfer or ownership reconstruction occurs here.
            download_f32(grouped.buffer()?, pairs.len() * FF)?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        hidden = Some(scope.allocate(pairs.len() * FF * 4)?);
        context
            .moe_swiglu_columns(
                gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                hidden
                    .as_mut()
                    .ok_or(Error::IdentityMismatch)?
                    .buffer_mut()?,
                pairs.len(),
            )
            .map_err(driver_error)?;
        let hidden_values = download_f32(
            hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            pairs.len() * FF,
        )?;
        let kind = weights
            .kind(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        let format = match kind {
            MoeMatrixKind::RoutedIq4Nl => RoutedFormat::IQ4_NL,
            MoeMatrixKind::Q2_0 => RoutedFormat::Q2_0,
            _ => return Err(Error::Unsupported(Stage::MoeExpert)),
        };
        let mut selections = Vec::new();
        selections
            .try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            packets[pair.row].validate(&origins[pair.row], binding,
                rows[pair.row].row().route.identity())?;
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
        scope.project_columns_direct(
            &selections,
            |out, cancel| {
                let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                let result = match matrix {
                    CachedMoeMatrix::Raw(raw) => {
                        context.project_routed_down_columns(raw, input, out, pairs.len(), format)
                    }
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_down_columns(
                            input,
                            u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?,
                            out,
                        )
                    }
                };
                match result {
                    Ok(()) => Ok(()),
                    // A later column's quantizer refusal must not overtake an
                    // earlier column's original Down NonFinite. No grouped
                    // projection ran and these private outputs are discarded.
                    // Replay only this numerical refusal in original row order
                    // using the exact finite hidden values already read back.
                    Err(DriverError::InvalidQ8Activation) => ordered_down_refusal(
                        context,
                        kind,
                        matrix,
                        &hidden_values,
                        &selections,
                        scope,
                        cancel,
                    ),
                    Err(error) => Err(driver_error(error)),
                }
            },
            |source, cancel| {
                // Private grouping has one pair per actual row, in ascending
                // row order. Validate all row origins before mutable loans.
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
                if next != pairs.len() { return Err(Error::IdentityMismatch); }
                super::super::moe_down::ResidentPackedDown::copy_group_with(scope, &mut targets, |copies| {
                    context.copy_routed_down_columns_to_slots(source, pairs.len(), copies)
                        .map_err(driver_error)?;
                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    direct_gpu::copy_completed();
                    if cancel() { return Err(Error::Unsupported(Stage::Executor)); }
                    // Actual immutable row/binding/selection remains current
                    // after completion, before any coverage is published.
                    for pair in pairs {
                        actual.validate_ffn_row(actual.micro_row_index(pair.row)?,
                            rows[pair.row].row().route.identity().layer(), &rows[pair.row])?;
                        let row = rows[pair.row].row();
                        let id = row.route.identity();
                        row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
                        if !origins[pair.row].binding.matches(&binding.identity())
                            || origins[pair.row].identity != id {
                            return Err(Error::IdentityMismatch);
                        }
                    }
                    Ok(())
                })
            },
            cancelled,
        )?;
        Ok(())
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for owner in hidden.into_iter().chain(up).chain(gate) {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and(cleanup)
}
