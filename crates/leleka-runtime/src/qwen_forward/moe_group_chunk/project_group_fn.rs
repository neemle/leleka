//! Moved out of the parent module by STRA-338: fn project_group.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_group<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    down: &mut [[Option<ActualDown<'ctx>>; K]],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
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
            let adaptive_workspace = uses_adaptive(cache) && use_direct_packets(cache);
            let matrix = cache.matrix(binding, weights, selection, role)?;
            if adaptive_workspace {
                // Reuse the already charged actor workspace at the original
                // role boundary; the actual matrix loan stays alive through
                // this complete projection. Gate and Up remain separate calls.
                scope.with_workspace(|workspace| {
                    match matrix {
                        CachedMoeMatrix::Raw(raw) => workspace.project_gate_up_columns(
                            raw,
                            &refs,
                            grouped.buffer_mut()?,
                            format,
                        ),
                        CachedMoeMatrix::Dual(actual, owner) => {
                            if dual_routed_format(actual) != format {
                                return Err(Error::IdentityMismatch);
                            }
                            owner.native_gate_up_columns_in(workspace, &refs, grouped.buffer_mut()?)
                        }
                    }
                    .map_err(driver_error)
                })?;
            } else {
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
            }
            // Preserve the original finite Gate then Up stage boundary. No
            // per-column transfer or ownership reconstruction occurs here.
            if uses_adaptive(cache) {
                scope.finite_stage(grouped.buffer()?, if role == MoeMatrixRole::Gate {
                    leleka_cuda_driver::RoutedFiniteStage::Gate
                } else { leleka_cuda_driver::RoutedFiniteStage::Up }, pairs.len())?;
            } else { download_f32(grouped.buffer()?, pairs.len() * FF)?; }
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
        let hidden_values = if uses_adaptive(cache) {
            scope.finite_stage(hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                leleka_cuda_driver::RoutedFiniteStage::Hidden, pairs.len())?;
            None
        } else { Some(download_f32(hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?, pairs.len() * FF)?) };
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
            if down[pair.row][pair.slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let adaptive_workspace = uses_adaptive(cache) && use_direct_packets(cache);
        let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
        let outputs = scope.project_columns(
            &selections,
            |out, cancel| {
                let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                if adaptive_workspace {
                    return scope.with_workspace(|workspace| {
                        let result = match matrix {
                            CachedMoeMatrix::Raw(raw) => workspace.project_down_columns(
                                raw, input, out, pairs.len(), format,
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
                            // A drained numerical refusal releases the exclusive
                            // workspace loan after the same ascending-row replay.
                            Err(DriverError::InvalidQ8Activation) => {
                                let actual_values = match &hidden_values {
                                    Some(values) => values.clone(),
                                    None => download_f32(input, pairs.len() * FF)?,
                                };
                                ordered_down_refusal(context, kind, matrix, &actual_values, &selections, scope, cancel)
                            }
                            Err(error) => Err(driver_error(error)),
                        }
                    });
                }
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
                    Err(DriverError::InvalidQ8Activation) => {
                        let actual_values = match &hidden_values {
                            Some(values) => values.clone(),
                            None => download_f32(input, pairs.len() * FF)?,
                        };
                        ordered_down_refusal(context, kind, matrix, &actual_values, &selections, scope, cancel)
                    },
                    Err(error) => Err(driver_error(error)),
                }
            },
            cancelled,
        )?;
        if outputs.len() != pairs.len() {
            return Err(Error::IdentityMismatch);
        }
        for (output, pair) in outputs.into_iter().zip(pairs) {
            down[pair.row][pair.slot] = Some(ActualDown {
                origin: Rc::clone(&origins[pair.row]),
                selection: MoeExpertSelection::Routed { slot: pair.slot },
                output,
            });
        }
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
