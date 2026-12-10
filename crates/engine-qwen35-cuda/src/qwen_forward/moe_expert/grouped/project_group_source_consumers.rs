//! Source-backed direct group: Gate, Up, SwiGLU and Down of one expert read through the opened routed source scope.
//! The scope ends after the last private consumer and before any packet coverage or group acceptance; a failure
//! discards every copied private packet. Also checks that the source members match the group descriptors.

#[cfg(all(test, target_arch = "x86_64"))]
use super::direct_gpu;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::packet_run_project_group_direct::{
    DirectGroup, DirectRun, DownBuffers, DownProjection, GroupBuffers, RefusalReplay,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::project_group_shared_fns::{
    GateUpColumns, close_group_buffers, down_kind_format, down_outcome, gate_up_format, hidden_buffer,
    launch_down_in_workspace, packet_targets, prepared_refs, swiglu_into_hidden,
};
use super::{
    CachedMoeMatrix, DeviceBuffer, DownColumns, DownSelection, Error, FF, MoeMatrixRole, MoeWeightCache,
    PacketGroupMembers, Result, RoutedFormat, RoutedGateUpQ8, SourceMatrix, Stage, TransportBuffer, binding_error,
    download_f32, driver_error, dual_routed_format, ordered_down_refusal, validate_packet_pairs,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::model_binding::weight_binding::MoeRoutedSourceScope;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::moe_weight_cache::RoutedSourceHealth;

/// The Down matrix of the only member of the routed source scope a direct group reads.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
const ONLY_MEMBER_DOWN: SourceMatrix = SourceMatrix { member: 0, role: MoeMatrixRole::Down };

/// The weight cache and the opened routed-source scope the matrices of one source-backed group are read through.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
struct SourceMatrices<'a, 'cache, 'src, 'file> {
    cache: &'a mut MoeWeightCache<'cache>,
    source: &'a mut MoeRoutedSourceScope<'src, 'file>,
}

/// The grouped output of one Gate or Up role, its stored format and the finite stage that completes it.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
struct GateUpTarget<'a, 'ctx> {
    grouped: &'a mut TransportBuffer<'ctx>,
    format: RoutedFormat,
    stage: leleka_cuda_driver::RoutedFiniteStage,
}

/// One source-backed Down launch: the actor workspace it runs in, the Down matrix and the per-pair selections.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
struct SourceDownLaunch<'a, 'ctx> {
    workspace: &'a mut leleka_cuda_driver::RoutedGroupWorkspace<'ctx>,
    projection: DownProjection<'a>,
    selections: &'a [DownSelection],
}

/// What ends the source scope after the last private consumer: the cache health and the opened source itself.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct SourceTail<'a, 'ctx, 'src, 'file> {
    pub(super) health: &'a RoutedSourceHealth<'a, 'ctx>,
    pub(super) source: &'a mut MoeRoutedSourceScope<'src, 'file>,
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn project_group_source_consumers<'ctx>(
    group: DirectGroup<'_, 'ctx>,
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
    source: &mut MoeRoutedSourceScope<'_, '_>,
) -> Result<()> {
    let DirectGroup { binding, rows, pairs, scope, origins, .. } = group;
    let DirectRun { actual, packets, cancelled } = run;
    validate_packet_pairs(actual, binding, PacketGroupMembers { rows, pairs, origins }, packets)?;
    source.validate_binding(binding).map_err(binding_error)?;
    check_source_members(source, pairs.len())?;
    let mut buffers = GroupBuffers::default();
    let matrices = SourceMatrices { cache, source };
    let operation = group.run_source(matrices, prepared, DirectRun { actual, packets, cancelled }, &mut buffers);
    scope.record(&operation);
    let GroupBuffers { gate, up, hidden } = buffers;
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
    fn run_source(
        &self,
        mut matrices: SourceMatrices<'_, '_, '_, '_>,
        prepared: &[RoutedGateUpQ8<'_>],
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        buffers: &mut GroupBuffers<'ctx>,
    ) -> Result<()> {
        let DirectRun { actual, packets, cancelled } = run;
        self.source_gate_up(&mut matrices, prepared, cancelled, buffers)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.source_swiglu(buffers)?;
        self.source_down(&mut matrices, DirectRun { actual, packets, cancelled }, &buffers.hidden)
    }

    fn source_gate_up(
        &self,
        matrices: &mut SourceMatrices<'_, '_, '_, '_>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        buffers: &mut GroupBuffers<'ctx>,
    ) -> Result<()> {
        let (pairs, scope) = (self.pairs, self.scope);
        let (gate, up) = (&mut buffers.gate, &mut buffers.up);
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
            let target = GateUpTarget { grouped, format, stage };
            self.source_gate_up_role(matrices, &mut columns, MoeMatrixRole::Gate, target)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.source_up(matrices, &mut columns, up)
        })
    }

    fn source_up(
        &self,
        matrices: &mut SourceMatrices<'_, '_, '_, '_>,
        columns: &mut leleka_cuda_driver::RoutedColumnsLoan<'_, '_, '_, 'ctx>,
        up: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let format = gate_up_format(self.weights, self.selection, MoeMatrixRole::Up)?;
        *up = Some(self.scope.allocate(self.pairs.len() * FF * 4)?);
        let grouped = up.as_mut().ok_or(Error::IdentityMismatch)?;
        // Same full Up completion precedes SwiGLU and Down reuse.
        let stage = leleka_cuda_driver::RoutedFiniteStage::Up;
        self.source_gate_up_role(matrices, columns, MoeMatrixRole::Up, GateUpTarget { grouped, format, stage })
    }

    fn source_gate_up_role(
        &self,
        matrices: &mut SourceMatrices<'_, '_, '_, '_>,
        columns: &mut leleka_cuda_driver::RoutedColumnsLoan<'_, '_, '_, 'ctx>,
        role: MoeMatrixRole,
        target: GateUpTarget<'_, 'ctx>,
    ) -> Result<()> {
        let GateUpTarget { grouped, format, stage } = target;
        matrices.cache.with_matrix_routed_source(
            self.binding,
            matrices.source,
            SourceMatrix { member: 0, role },
            |matrix, _, _| {
                match matrix {
                    CachedMoeMatrix::Raw(raw) => columns.project_gate_up(raw, grouped.buffer_mut()?, format),
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != Some(format) {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_gate_up_columns_loan(columns, grouped.buffer_mut()?)
                    }
                }
                .map_err(driver_error)?;
                self.scope.finite_stage(grouped.buffer()?, stage, self.pairs.len())?;
                Ok(())
            },
        )
    }

    fn source_swiglu(&self, buffers: &mut GroupBuffers<'ctx>) -> Result<()> {
        let (gate, up, hidden) = (&buffers.gate, &buffers.up, &mut buffers.hidden);
        swiglu_into_hidden(self.context, self.scope, GateUpColumns { gate, up }, hidden, self.pairs.len())?;
        let stage = leleka_cuda_driver::RoutedFiniteStage::Hidden;
        self.scope.finite_stage(hidden_buffer(hidden)?, stage, self.pairs.len())
    }

    fn source_down(
        &self,
        matrices: &mut SourceMatrices<'_, '_, '_, '_>,
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        hidden: &Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        let DirectRun { actual, packets, cancelled } = run;
        let (binding, scope) = (self.binding, self.scope);
        let (kind, format) = down_kind_format(self.weights, self.selection)?;
        let selections = self.packet_selections(packets)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        scope.with_workspace(|workspace| {
            matrices.cache.with_matrix_routed_source(
                binding,
                matrices.source,
                ONLY_MEMBER_DOWN,
                |matrix, health, source| {
                    let projection = DownProjection { kind, format, matrix };
                    let launch = SourceDownLaunch { workspace, projection, selections: &selections };
                    let run = DirectRun { actual, packets: &mut *packets, cancelled: &mut *cancelled };
                    self.project_source_down(launch, SourceTail { health, source }, hidden, run)
                },
            )
        })?;
        Ok(())
    }

    /// The grouped Down projection of a source-backed group, then the copy of its columns into the row packets.
    fn project_source_down(
        &self,
        launch: SourceDownLaunch<'_, 'ctx>,
        tail: SourceTail<'_, '_, '_, '_>,
        hidden: &Option<TransportBuffer<'ctx>>,
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<()> {
        let SourceDownLaunch { workspace, projection, selections } = launch;
        let DirectRun { actual, packets, cancelled } = run;
        self.scope.project_columns_direct(
            selections,
            |out, cancel| {
                let input = hidden_buffer(hidden)?;
                let launch = SourceDownLaunch { workspace: &mut *workspace, projection, selections };
                self.source_down_columns(launch, DownBuffers { input, out }, cancel)
            },
            |down_source, cancel| {
                let copy_run = DirectRun { actual, packets: &mut *packets, cancelled: cancel };
                self.source_copy_down(copy_run, tail, down_source)
            },
            cancelled,
        )
    }

    /// Only the numerical refusal needs host values. The unchanged full Hidden download observes the same alive
    /// allocation, then original ascending-row arbitration runs.
    fn source_down_columns(
        &self,
        launch: SourceDownLaunch<'_, 'ctx>,
        buffers: DownBuffers<'_, 'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let SourceDownLaunch { workspace, projection, selections } = launch;
        let DownProjection { format, matrix, .. } = projection;
        let DownBuffers { input, out } = buffers;
        let pairs = self.pairs;
        let columns = DownColumns { total: pairs.len(), format };
        let result = launch_down_in_workspace(workspace, matrix, input, out, columns)?;
        down_outcome(result, || {
            let hidden_values = download_f32(input, pairs.len() * FF)?;
            let replay = RefusalReplay { hidden_values: &hidden_values, selections };
            ordered_down_refusal(self.context, projection, replay, self.scope, cancel)
        })
    }

    /// Private grouping has one pair per actual row, in ascending row order. Validate all row origins before
    /// mutable loans. The actual opened-FD scope ends after the final private consumer, before any packet
    /// coverage or group acceptance; failure discards all copied private packets.
    fn source_copy_down(
        &self,
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        tail: SourceTail<'_, '_, '_, '_>,
        down_source: &DeviceBuffer<'ctx>,
    ) -> Result<()> {
        let DirectRun { actual, packets, cancelled: cancel } = run;
        let SourceTail { health, source } = tail;
        let (context, binding, pairs) = (self.context, self.binding, self.pairs);
        let members = PacketGroupMembers { rows: self.rows, pairs, origins: self.origins };
        validate_packet_pairs(actual, binding, members, packets)?;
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
