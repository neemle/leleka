//! Moved out of the parent module by STRA-338: fn project_group_source_consumers.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::project_group_direct_fn::{DirectGroup, down_format, gate_up_format, packet_targets};
#[allow(unused_imports)]
use super::*;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::model_binding::qwen4exp_input::MoeRoutedSourceScope;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::moe_weight_cache::RoutedSourceHealth;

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
    source: &mut MoeRoutedSourceScope<'_, '_>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    source.validate_binding(binding).map_err(binding_error)?;
    check_source_members(source, pairs.len())?;
    let group = DirectGroup { context, binding, rows, pairs, scope, origins, weights, selection };
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation =
        group.run_source(cache, prepared, actual, packets, cancelled, source, &mut gate, &mut up, &mut hidden);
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

/// Fixed actual group member descriptors retain every original geometry,
/// role and same-expert check without another zero-byte fstat per member.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn check_source_members(source: &mut MoeRoutedSourceScope<'_, '_>, members: usize) -> Result<()> {
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = source.descriptor(0, role).map_err(binding_error)?;
        for member in 0..members {
            if source.descriptor(member, role).map_err(binding_error)? != original {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    Ok(())
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> DirectGroup<'_, 'ctx> {
    #[allow(clippy::too_many_arguments)]
    fn run_source(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        gate: &mut Option<TransportBuffer<'ctx>>,
        up: &mut Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        self.source_gate_up(cache, prepared, cancelled, source, gate, up)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.source_swiglu(gate, up, hidden)?;
        self.source_down(cache, actual, packets, cancelled, source, hidden)
    }

    fn source_gate_up(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        gate: &mut Option<TransportBuffer<'ctx>>,
        up: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let (pairs, scope) = (self.pairs, self.scope);
        let mut refs = Vec::new();
        refs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            refs.push(&prepared[pair.row]);
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let format = gate_up_format(self.weights, self.selection, MoeMatrixRole::Gate)?;
        *gate = Some(scope.allocate(pairs.len() * FF * 4)?);
        let grouped = gate.as_mut().ok_or(Error::IdentityMismatch)?;
        scope.with_workspace(|workspace| {
            // Infallible transport loan: Gate's original admission above stays
            // first. This exact prepared list remains borrowed through Up.
            let mut columns = workspace.begin_columns(&refs);
            // Same full Gate completion precedes every Up operation.
            let stage = leleka_cuda_driver::RoutedFiniteStage::Gate;
            self.source_gate_up_role(cache, source, &mut columns, MoeMatrixRole::Gate, grouped, format, stage)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let format = gate_up_format(self.weights, self.selection, MoeMatrixRole::Up)?;
            *up = Some(scope.allocate(pairs.len() * FF * 4)?);
            let grouped = up.as_mut().ok_or(Error::IdentityMismatch)?;
            // Same full Up completion precedes SwiGLU and Down reuse.
            let stage = leleka_cuda_driver::RoutedFiniteStage::Up;
            self.source_gate_up_role(cache, source, &mut columns, MoeMatrixRole::Up, grouped, format, stage)?;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn source_gate_up_role(
        &self,
        cache: &mut MoeWeightCache<'_>,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        columns: &mut leleka_cuda_driver::RoutedColumnsLoan<'_, '_, '_, 'ctx>,
        role: MoeMatrixRole,
        grouped: &mut TransportBuffer<'ctx>,
        format: RoutedFormat,
        stage: leleka_cuda_driver::RoutedFiniteStage,
    ) -> Result<()> {
        cache.with_matrix_routed_source(self.binding, source, 0, role, |matrix, _, _| {
            match matrix {
                CachedMoeMatrix::Raw(raw) => columns.project_gate_up(raw, grouped.buffer_mut()?, format),
                CachedMoeMatrix::Dual(actual, owner) => {
                    if dual_routed_format(actual) != format {
                        return Err(Error::IdentityMismatch);
                    }
                    owner.native_gate_up_columns_loan(columns, grouped.buffer_mut()?)
                }
            }
            .map_err(driver_error)?;
            self.scope.finite_stage(grouped.buffer()?, stage, self.pairs.len())?;
            Ok(())
        })
    }

    fn source_swiglu(
        &self,
        gate: &Option<TransportBuffer<'ctx>>,
        up: &Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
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
        scope.finite_stage(
            hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            leleka_cuda_driver::RoutedFiniteStage::Hidden,
            pairs.len(),
        )
    }

    fn source_down(
        &self,
        cache: &mut MoeWeightCache<'_>,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        hidden: &Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let (binding, pairs, scope) = (self.binding, self.pairs, self.scope);
        let kind = self.weights.kind(self.selection, MoeMatrixRole::Down).map_err(binding_error)?;
        let format = down_format(kind)?;
        let mut selections = Vec::new();
        selections.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            packets[pair.row].validate(&self.origins[pair.row], binding, self.rows[pair.row].row().route.identity())?;
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        scope.with_workspace(|workspace| {
            cache.with_matrix_routed_source(binding, source, 0, MoeMatrixRole::Down, |matrix, health, source| {
                scope.project_columns_direct(
                    &selections,
                    |out, cancel| {
                        let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                        self.source_down_columns(workspace, matrix, kind, format, input, out, &selections, cancel)
                    },
                    |down_source, cancel| self.source_copy_down(actual, packets, health, source, down_source, cancel),
                    cancelled,
                )
            })
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn source_down_columns(
        &self,
        workspace: &mut leleka_cuda_driver::RoutedGroupWorkspace<'ctx>,
        matrix: CachedMoeMatrix<'_, '_>,
        kind: MoeMatrixKind,
        format: RoutedFormat,
        input: &DeviceBuffer<'ctx>,
        out: &mut DeviceBuffer<'ctx>,
        selections: &[DownSelection],
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let pairs = self.pairs;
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
            // A later column's quantizer refusal must not overtake an
            // earlier column's original Down NonFinite. No grouped
            // projection ran and these private outputs are discarded.
            // Only this numerical refusal needs host values. The
            // unchanged full Hidden download observes the same alive
            // allocation, then original ascending-row arbitration runs.
            Err(DriverError::InvalidQ8Activation) => {
                let hidden_values = download_f32(input, pairs.len() * FF)?;
                ordered_down_refusal(self.context, kind, matrix, &hidden_values, selections, self.scope, cancel)
            }
            Err(error) => Err(driver_error(error)),
        }
    }

    fn source_copy_down(
        &self,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        health: &RoutedSourceHealth<'_, '_>,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        down_source: &DeviceBuffer<'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, binding, pairs) = (self.context, self.binding, self.pairs);
        // Private grouping has one pair per actual row, in ascending
        // row order. Validate all row origins before mutable loans.
        validate_packet_pairs(actual, binding, self.rows, pairs, self.origins, packets)?;
        let mut targets = packet_targets(pairs, packets)?;
        super::super::moe_down::ResidentPackedDown::copy_group_with(self.scope, &mut targets, |copies| {
            context.copy_routed_down_columns_to_slots(down_source, pairs.len(), copies).map_err(driver_error)?;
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
            self.validate_completed_rows(actual)
        })
    }
}
