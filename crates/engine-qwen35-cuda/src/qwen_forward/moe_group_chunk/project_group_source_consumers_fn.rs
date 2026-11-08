//! Moved out of the parent module by STRA-338: fn project_group_source_consumers.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::project_group_direct_fn::DirectGroup;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::project_group_shared_fns::{
    close_group_buffers, down_kind_format, down_outcome, gate_up_format, hidden_buffer, launch_down_in_workspace,
    packet_targets, prepared_refs, swiglu_into_hidden,
};
#[allow(unused_imports)]
use super::*;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::model_binding::qwen4exp_input::MoeRoutedSourceScope;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::moe_weight_cache::RoutedSourceHealth;

/// The Down matrix of the only member of the routed source scope a direct group reads.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
const ONLY_MEMBER_DOWN: SourceMatrix = SourceMatrix { member: 0, role: MoeMatrixRole::Down };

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
    operation.and(close_group_buffers(hidden, up, gate))
}

/// Fixed actual group member descriptors retain every original geometry,
/// role and same-expert check without another zero-byte fstat per member.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn check_source_members(source: &mut MoeRoutedSourceScope<'_, '_>, members: usize) -> Result<()> {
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
        let refs = prepared_refs(pairs, prepared)?;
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
            self.source_up(cache, source, &mut columns, up)
        })
    }

    fn source_up(
        &self,
        cache: &mut MoeWeightCache<'_>,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        columns: &mut leleka_cuda_driver::RoutedColumnsLoan<'_, '_, '_, 'ctx>,
        up: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let format = gate_up_format(self.weights, self.selection, MoeMatrixRole::Up)?;
        *up = Some(self.scope.allocate(self.pairs.len() * FF * 4)?);
        let grouped = up.as_mut().ok_or(Error::IdentityMismatch)?;
        // Same full Up completion precedes SwiGLU and Down reuse.
        let stage = leleka_cuda_driver::RoutedFiniteStage::Up;
        self.source_gate_up_role(cache, source, columns, MoeMatrixRole::Up, grouped, format, stage)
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
        cache.with_matrix_routed_source(self.binding, source, SourceMatrix { member: 0, role }, |matrix, _, _| {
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
        swiglu_into_hidden(self.context, self.scope, gate, up, hidden, self.pairs.len())?;
        let stage = leleka_cuda_driver::RoutedFiniteStage::Hidden;
        self.scope.finite_stage(hidden_buffer(hidden)?, stage, self.pairs.len())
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
        let (kind, format) = down_kind_format(self.weights, self.selection)?;
        let selections = self.packet_selections(packets)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        scope.with_workspace(|workspace| {
            cache.with_matrix_routed_source(binding, source, ONLY_MEMBER_DOWN, |matrix, health, source| {
                scope.project_columns_direct(
                    &selections,
                    |out, cancel| {
                        let input = hidden_buffer(hidden)?;
                        self.source_down_columns(workspace, matrix, kind, format, input, out, &selections, cancel)
                    },
                    |down_source, cancel| self.source_copy_down(actual, packets, health, source, down_source, cancel),
                    cancelled,
                )
            })
        })?;
        Ok(())
    }

    /// Only the numerical refusal needs host values. The unchanged full Hidden download observes the same alive
    /// allocation, then original ascending-row arbitration runs.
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
        let result = launch_down_in_workspace(workspace, matrix, input, out, pairs.len(), format)?;
        down_outcome(result, || {
            let hidden_values = download_f32(input, pairs.len() * FF)?;
            ordered_down_refusal(self.context, kind, matrix, &hidden_values, selections, self.scope, cancel)
        })
    }

    /// Private grouping has one pair per actual row, in ascending row order. Validate all row origins before
    /// mutable loans. The actual opened-FD scope ends after the final private consumer, before any packet
    /// coverage or group acceptance; failure discards all copied private packets.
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
        validate_packet_pairs(actual, binding, self.rows, pairs, self.origins, packets)?;
        let mut targets = packet_targets(pairs, packets)?;
        super::super::moe_down::ResidentPackedDown::copy_group_with(self.scope, &mut targets, |copies| {
            context.copy_routed_down_columns_to_slots(down_source, pairs.len(), copies).map_err(driver_error)?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            direct_gpu::copy_completed();
            if cancel() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            source.finish().map_err(binding_error)?;
            health.validate(binding, context)?;
            // Actual immutable row/binding/selection remains current
            // after successful source finish, before coverage publish.
            self.validate_completed_rows(actual)
        })
    }
}
