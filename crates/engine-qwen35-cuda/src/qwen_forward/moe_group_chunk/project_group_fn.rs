//! Moved out of the parent module by STRA-338: fn project_group.

#[allow(unused_imports)]
use super::project_group_direct_fn::{check_group_descriptors, down_format, gate_up_format};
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
    check_group_descriptors(binding, rows, pairs, weights, selection)?;
    let group = ResidentGroup { context, binding, pairs, scope, origins, weights, selection };
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation = group.run(cache, prepared, down, cancelled, &mut gate, &mut up, &mut hidden);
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

/// One expert's row/slot pairs projected through the resident (or adaptive workspace) path.
#[derive(Clone, Copy)]
struct ResidentGroup<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    binding: &'a ModelBinding,
    pairs: &'a [Pair],
    scope: &'a DownScope<'ctx>,
    origins: &'a [Rc<DownOrigin>],
    weights: &'a MoeExpertWeights,
    selection: MoeExpertSelection,
}

impl<'a, 'ctx> ResidentGroup<'a, 'ctx> {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
        gate: &mut Option<TransportBuffer<'ctx>>,
        up: &mut Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        self.project_gate_up(cache, prepared, cancelled, gate, up)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let hidden_values = self.swiglu_hidden(cache, gate, up, hidden)?;
        self.project_down(cache, down, cancelled, hidden, &hidden_values)
    }

    fn project_gate_up(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        gate: &mut Option<TransportBuffer<'ctx>>,
        up: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let mut refs = Vec::new();
        refs.try_reserve_exact(self.pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in self.pairs {
            refs.push(&prepared[pair.row]);
        }
        for (role, output) in [(MoeMatrixRole::Gate, gate), (MoeMatrixRole::Up, up)] {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.project_gate_up_role(cache, &refs, role, output)?;
        }
        Ok(())
    }

    fn project_gate_up_role(
        &self,
        cache: &mut MoeWeightCache<'_>,
        refs: &[&RoutedGateUpQ8<'_>],
        role: MoeMatrixRole,
        output: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let (binding, pairs, scope, selection) = (self.binding, self.pairs, self.scope, self.selection);
        let format = gate_up_format(self.weights, selection, role)?;
        *output = Some(scope.allocate(pairs.len() * FF * 4)?);
        let grouped = output.as_mut().ok_or(Error::IdentityMismatch)?;
        let adaptive_workspace = uses_adaptive(cache) && use_direct_packets(cache);
        let matrix = cache.matrix(binding, self.weights, selection, role)?;
        if adaptive_workspace {
            self.gate_up_in_workspace(matrix, refs, grouped, format)?;
        } else {
            self.gate_up_plain(matrix, refs, grouped, format)?;
        }
        // Preserve the original finite Gate then Up stage boundary. No
        // per-column transfer or ownership reconstruction occurs here.
        if uses_adaptive(cache) {
            scope.finite_stage(
                grouped.buffer()?,
                if role == MoeMatrixRole::Gate {
                    leleka_cuda_driver::RoutedFiniteStage::Gate
                } else {
                    leleka_cuda_driver::RoutedFiniteStage::Up
                },
                pairs.len(),
            )?;
        } else {
            download_f32(grouped.buffer()?, pairs.len() * FF)?;
        }
        Ok(())
    }

    /// Reuse the already charged actor workspace at the original
    /// role boundary; the actual matrix loan stays alive through
    /// this complete projection. Gate and Up remain separate calls.
    fn gate_up_in_workspace(
        &self,
        matrix: CachedMoeMatrix<'_, '_>,
        refs: &[&RoutedGateUpQ8<'_>],
        grouped: &mut TransportBuffer<'ctx>,
        format: RoutedFormat,
    ) -> Result<()> {
        self.scope.with_workspace(|workspace| {
            match matrix {
                CachedMoeMatrix::Raw(raw) => {
                    workspace.project_gate_up_columns(raw, refs, grouped.buffer_mut()?, format)
                }
                CachedMoeMatrix::Dual(actual, owner) => {
                    if dual_routed_format(actual) != format {
                        return Err(Error::IdentityMismatch);
                    }
                    owner.native_gate_up_columns_in(workspace, refs, grouped.buffer_mut()?)
                }
            }
            .map_err(driver_error)
        })
    }

    fn gate_up_plain(
        &self,
        matrix: CachedMoeMatrix<'_, '_>,
        refs: &[&RoutedGateUpQ8<'_>],
        grouped: &mut TransportBuffer<'ctx>,
        format: RoutedFormat,
    ) -> Result<()> {
        match matrix {
            CachedMoeMatrix::Raw(raw) => {
                self.context.project_routed_gate_up_columns(raw, refs, grouped.buffer_mut()?, format)
            }
            CachedMoeMatrix::Dual(actual, owner) => {
                if dual_routed_format(actual) != format {
                    return Err(Error::IdentityMismatch);
                }
                owner.native_gate_up_columns(refs, grouped.buffer_mut()?)
            }
        }
        .map_err(driver_error)
    }

    fn swiglu_hidden(
        &self,
        cache: &MoeWeightCache<'_>,
        gate: &Option<TransportBuffer<'ctx>>,
        up: &Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<Option<Box<[f32]>>> {
        let (pairs, scope) = (self.pairs, self.scope);
        *hidden = Some(scope.allocate(pairs.len() * FF * 4)?);
        self.context
            .moe_swiglu_columns(
                gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                hidden.as_mut().ok_or(Error::IdentityMismatch)?.buffer_mut()?,
                pairs.len(),
            )
            .map_err(driver_error)?;
        Ok(if uses_adaptive(cache) {
            scope.finite_stage(
                hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                leleka_cuda_driver::RoutedFiniteStage::Hidden,
                pairs.len(),
            )?;
            None
        } else {
            Some(download_f32(hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?, pairs.len() * FF)?)
        })
    }

    fn project_down(
        &self,
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
        hidden: &Option<TransportBuffer<'ctx>>,
        hidden_values: &Option<Box<[f32]>>,
    ) -> Result<()> {
        let (binding, pairs, scope, selection) = (self.binding, self.pairs, self.scope, self.selection);
        let kind = self.weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
        let format = down_format(kind)?;
        let mut selections = Vec::new();
        selections.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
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
        let matrix = cache.matrix(binding, self.weights, selection, MoeMatrixRole::Down)?;
        let outputs = scope.project_columns(
            &selections,
            |out, cancel| {
                let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                let args = DownArgs { kind, format, input, hidden_values, selections: &selections };
                if adaptive_workspace {
                    return self.down_in_workspace(matrix, &args, out, cancel);
                }
                self.down_plain(matrix, &args, out, cancel)
            },
            cancelled,
        )?;
        if outputs.len() != pairs.len() {
            return Err(Error::IdentityMismatch);
        }
        for (output, pair) in outputs.into_iter().zip(pairs) {
            down[pair.row][pair.slot] = Some(ActualDown {
                origin: Rc::clone(&self.origins[pair.row]),
                selection: MoeExpertSelection::Routed { slot: pair.slot },
                output,
            });
        }
        Ok(())
    }

    fn down_in_workspace(
        &self,
        matrix: CachedMoeMatrix<'_, '_>,
        args: &DownArgs<'_, 'ctx>,
        out: &mut DeviceBuffer<'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, pairs, scope) = (self.context, self.pairs, self.scope);
        let (format, input) = (args.format, args.input);
        scope.with_workspace(|workspace| {
            let result = match matrix {
                CachedMoeMatrix::Raw(raw) => workspace.project_down_columns(raw, input, out, pairs.len(), format),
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
                    let actual_values = args.refusal_values(pairs.len())?;
                    ordered_down_refusal(context, args.kind, matrix, &actual_values, args.selections, scope, cancel)
                }
                Err(error) => Err(driver_error(error)),
            }
        })
    }

    fn down_plain(
        &self,
        matrix: CachedMoeMatrix<'_, '_>,
        args: &DownArgs<'_, 'ctx>,
        out: &mut DeviceBuffer<'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, pairs, scope) = (self.context, self.pairs, self.scope);
        let (format, input) = (args.format, args.input);
        let result = match matrix {
            CachedMoeMatrix::Raw(raw) => context.project_routed_down_columns(raw, input, out, pairs.len(), format),
            CachedMoeMatrix::Dual(actual, owner) => {
                if dual_routed_format(actual) != format {
                    return Err(Error::IdentityMismatch);
                }
                owner.native_down_columns(input, u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?, out)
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
                let actual_values = args.refusal_values(pairs.len())?;
                ordered_down_refusal(context, args.kind, matrix, &actual_values, args.selections, scope, cancel)
            }
            Err(error) => Err(driver_error(error)),
        }
    }
}

/// The Down projection inputs shared by the workspace and plain launches.
struct DownArgs<'a, 'ctx> {
    kind: MoeMatrixKind,
    format: RoutedFormat,
    input: &'a DeviceBuffer<'ctx>,
    hidden_values: &'a Option<Box<[f32]>>,
    selections: &'a [DownSelection],
}

impl DownArgs<'_, '_> {
    /// The finite hidden values for the ascending-row refusal replay.
    fn refusal_values(&self, pairs: usize) -> Result<Box<[f32]>> {
        match self.hidden_values {
            Some(values) => Ok(values.clone()),
            None => download_f32(self.input, pairs * FF),
        }
    }
}
