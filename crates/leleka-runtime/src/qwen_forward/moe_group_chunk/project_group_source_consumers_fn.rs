//! Moved out of the parent module by STRA-338: fn project_group_source_consumers.

#[allow(unused_imports)]
use super::*;


#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn project_group_source_consumers<'ctx>(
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
    source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    source.validate_binding(binding).map_err(binding_error)?;
    // Fixed actual group member descriptors retain every original geometry,
    // role and same-expert check without another zero-byte fstat per member.
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = source.descriptor(0, role).map_err(binding_error)?;
        for member in 0..pairs.len() {
            if source.descriptor(member, role).map_err(binding_error)? != original {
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
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let format = match weights
            .kind(selection, MoeMatrixRole::Gate)
            .map_err(binding_error)?
        {
            MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
            MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
            MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
            MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
            _ => return Err(Error::Unsupported(Stage::MoeExpert)),
        };
        gate = Some(scope.allocate(pairs.len() * FF * 4)?);
        let grouped = gate.as_mut().ok_or(Error::IdentityMismatch)?;
        scope.with_workspace(|workspace| {
            // Infallible transport loan: Gate's original admission above stays
            // first. This exact prepared list remains borrowed through Up.
            let mut columns = workspace.begin_columns(&refs);
            cache.with_matrix_routed_source(binding, source, 0, MoeMatrixRole::Gate, |matrix, _, _| {
                match matrix {
                    CachedMoeMatrix::Raw(raw) => columns.project_gate_up(
                        raw,
                        grouped.buffer_mut()?,
                        format,
                    ),
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_gate_up_columns_loan(&mut columns, grouped.buffer_mut()?)
                    }
                }
                .map_err(driver_error)?;
                // Same full Gate completion precedes every Up operation.
                scope.finite_stage(
                    grouped.buffer()?,
                    leleka_cuda_driver::RoutedFiniteStage::Gate,
                    pairs.len(),
                )?;
                Ok(())
            })?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let format = match weights
                .kind(selection, MoeMatrixRole::Up)
                .map_err(binding_error)?
            {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            up = Some(scope.allocate(pairs.len() * FF * 4)?);
            let grouped = up.as_mut().ok_or(Error::IdentityMismatch)?;
            cache.with_matrix_routed_source(binding, source, 0, MoeMatrixRole::Up, |matrix, _, _| {
                match matrix {
                    CachedMoeMatrix::Raw(raw) => columns.project_gate_up(
                        raw,
                        grouped.buffer_mut()?,
                        format,
                    ),
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_gate_up_columns_loan(&mut columns, grouped.buffer_mut()?)
                    }
                }
                .map_err(driver_error)?;
                // Same full Up completion precedes SwiGLU and Down reuse.
                scope.finite_stage(
                    grouped.buffer()?,
                    leleka_cuda_driver::RoutedFiniteStage::Up,
                    pairs.len(),
                )?;
                Ok(())
            })?;
            Ok(())
        })?;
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
        scope.finite_stage(
            hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            leleka_cuda_driver::RoutedFiniteStage::Hidden,
            pairs.len(),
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
            packets[pair.row].validate(
                &origins[pair.row],
                binding,
                rows[pair.row].row().route.identity(),
            )?;
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        scope.with_workspace(|workspace| {
            cache.with_matrix_routed_source(
                binding,
                source,
                0,
                MoeMatrixRole::Down,
                |matrix, health, source| {
                    scope.project_columns_direct(
                        &selections,
                        |out, cancel| {
                            let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                            let result = match matrix {
                                CachedMoeMatrix::Raw(raw) => workspace.project_down_columns(
                                    raw,
                                    input,
                                    out,
                                    pairs.len(),
                                    format,
                                ),
                                CachedMoeMatrix::Dual(actual, owner) => {
                                    if dual_routed_format(actual) != format {
                                        return Err(Error::IdentityMismatch);
                                    }
                                    owner.native_down_columns_in(
                                        workspace,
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
                                // Only this numerical refusal needs host values. The
                                // unchanged full Hidden download observes the same alive
                                // allocation, then original ascending-row arbitration runs.
                                Err(DriverError::InvalidQ8Activation) => {
                                    let hidden_values = download_f32(input, pairs.len() * FF)?;
                                    ordered_down_refusal(context, kind, matrix, &hidden_values,
                                        &selections, scope, cancel)
                                },
                                Err(error) => Err(driver_error(error)),
                            }
                        },
                        |down_source, cancel| {
                            // Private grouping has one pair per actual row, in ascending
                            // row order. Validate all row origins before mutable loans.
                            validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
                            let mut targets = Vec::new();
                            targets
                                .try_reserve_exact(pairs.len())
                                .map_err(|_| Error::InputAllocation)?;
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
                            super::super::moe_down::ResidentPackedDown::copy_group_with(
                                scope,
                                &mut targets,
                                |copies| {
                                    context
                                        .copy_routed_down_columns_to_slots(
                                            down_source,
                                            pairs.len(),
                                            copies,
                                        )
                                        .map_err(driver_error)?;
                                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                                    direct_gpu::copy_completed();
                                    if cancel() {
                                        return Err(Error::Unsupported(Stage::Executor));
                                    }
                                    // End the actual opened-FD scope after the final private
                                    // consumer, before any packet coverage or group acceptance.
                                    // Failure discards all copied private packets.
                                    source.finish().map_err(binding_error)?;
                                    health.validate(binding, context)?;
                                    // Actual immutable row/binding/selection remains current
                                    // after successful source finish, before coverage publish.
                                    for pair in pairs {
                                        actual.validate_ffn_row(
                                            actual.micro_row_index(pair.row)?,
                                            rows[pair.row].row().route.identity().layer(),
                                            &rows[pair.row],
                                        )?;
                                        let row = rows[pair.row].row();
                                        let id = row.route.identity();
                                        row.validate(
                                            &binding.identity(),
                                            id.token(),
                                            id.position(),
                                            id.layer(),
                                        )?;
                                        if !origins[pair.row].binding.matches(&binding.identity())
                                            || origins[pair.row].identity != id
                                        {
                                            return Err(Error::IdentityMismatch);
                                        }
                                    }
                                    Ok(())
                                },
                            )
                        },
                        cancelled,
                    )
                },
            )
        })?;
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
