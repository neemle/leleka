//! Resident (or adaptive workspace) path that projects one expert group: Gate and Up, SwiGLU, then grouped Down
//! stored into the Down cells of the group's rows. Each Gate/Up role keeps the original finite stage boundary; a
//! numerical refusal of a later column is replayed in row order so it cannot overtake an earlier column's NonFinite.
//! Destination cells must still be empty.

use super::packet_run_project_group_direct::{DownProjection, GroupBuffers, RefusalReplay};
use super::project_group_shared_fns::{
    GateUpColumns, check_group_descriptors, close_group_buffers, down_kind_format, down_outcome, gate_up_format,
    gate_up_plain, hidden_buffer, launch_down_in_workspace, launch_down_plain, prepared_refs, swiglu_into_hidden,
};
use super::{
    ActualDown, CachedMoeMatrix, ChunkFfnRow, Context, DeviceBuffer, DownColumns, DownOrigin, DownScope, DownSelection,
    Error, FF, K, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole, MoeWeightCache,
    Pair, Rc, Result, RetainedDown, RoutedFormat, RoutedGateUpQ8, Stage, TransportBuffer, download_f32, driver_error,
    dual_routed_format, ordered_down_refusal, use_direct_packets, uses_adaptive,
};

/// One expert's row/slot pairs against the chunk rows, the Down scope and the Down origin of every row.
#[derive(Clone, Copy)]
pub(super) struct ExpertGroup<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) pairs: &'a [Pair],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origins: &'a [Rc<DownOrigin>],
}

pub(super) fn project_group<'ctx>(
    group: ExpertGroup<'_, 'ctx>,
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    down: &mut [[Option<ActualDown<'ctx>>; K]],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let ExpertGroup { context, binding, rows, pairs, scope, origins } = group;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    check_group_descriptors(binding, rows, pairs, weights, selection)?;
    let resident = ResidentGroup { context, binding, pairs, scope, origins, weights, selection };
    let mut buffers = GroupBuffers::default();
    let operation = resident.run(cache, prepared, ResidentRun { down, cancelled }, &mut buffers);
    scope.record(&operation);
    let GroupBuffers { gate, up, hidden } = buffers;
    operation.and(close_group_buffers(hidden, up, gate))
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

/// The Down output cells a resident group fills and the cancellation poll of its run.
struct ResidentRun<'a, 'ctx, C> {
    down: &'a mut [[Option<ActualDown<'ctx>>; K]],
    cancelled: &'a mut C,
}

/// The activated hidden rows of a resident group: the device buffer and, unless the adaptive path only checks
/// finiteness on the device, the finite host copy.
struct ResidentHidden<'a, 'ctx> {
    buffer: &'a Option<TransportBuffer<'ctx>>,
    values: &'a Option<Box<[f32]>>,
}

impl<'a, 'ctx> ResidentGroup<'a, 'ctx> {
    fn run(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        run: ResidentRun<'_, 'ctx, impl FnMut() -> bool>,
        buffers: &mut GroupBuffers<'ctx>,
    ) -> Result<()> {
        let ResidentRun { down, cancelled } = run;
        self.project_gate_up(cache, prepared, cancelled, buffers)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let hidden_values = self.swiglu_hidden(cache, &buffers.gate, &buffers.up, &mut buffers.hidden)?;
        let hidden = ResidentHidden { buffer: &buffers.hidden, values: &hidden_values };
        self.project_down(cache, down, cancelled, hidden)
    }

    fn project_gate_up(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        buffers: &mut GroupBuffers<'ctx>,
    ) -> Result<()> {
        let (gate, up) = (&mut buffers.gate, &mut buffers.up);
        let refs = prepared_refs(self.pairs, prepared)?;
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
            gate_up_plain(self.context, matrix, refs, grouped, format)?;
        }
        self.finish_gate_up(cache, grouped, role)
    }

    /// Preserve the original finite Gate then Up stage boundary. No
    /// per-column transfer or ownership reconstruction occurs here.
    fn finish_gate_up(
        &self,
        cache: &MoeWeightCache<'_>,
        grouped: &TransportBuffer<'ctx>,
        role: MoeMatrixRole,
    ) -> Result<()> {
        if uses_adaptive(cache) {
            let stage = if role == MoeMatrixRole::Gate {
                leleka_cuda_driver::RoutedFiniteStage::Gate
            } else {
                leleka_cuda_driver::RoutedFiniteStage::Up
            };
            self.scope.finite_stage(grouped.buffer()?, stage, self.pairs.len())?;
        } else {
            download_f32(grouped.buffer()?, self.pairs.len() * FF)?;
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
                    if dual_routed_format(actual) != Some(format) {
                        return Err(Error::IdentityMismatch);
                    }
                    owner.native_gate_up_columns_in(workspace, refs, grouped.buffer_mut()?)
                }
            }
            .map_err(driver_error)
        })
    }

    fn swiglu_hidden(
        &self,
        cache: &MoeWeightCache<'_>,
        gate: &Option<TransportBuffer<'ctx>>,
        up: &Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<Option<Box<[f32]>>> {
        let pairs = self.pairs;
        swiglu_into_hidden(self.context, self.scope, GateUpColumns { gate, up }, hidden, pairs.len())?;
        Ok(if uses_adaptive(cache) {
            let stage = leleka_cuda_driver::RoutedFiniteStage::Hidden;
            self.scope.finite_stage(hidden_buffer(hidden)?, stage, pairs.len())?;
            None
        } else {
            Some(download_f32(hidden_buffer(hidden)?, pairs.len() * FF)?)
        })
    }

    fn project_down(
        &self,
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
        hidden: ResidentHidden<'_, 'ctx>,
    ) -> Result<()> {
        let ResidentHidden { buffer: hidden, values: hidden_values } = hidden;
        let (binding, pairs, scope, selection) = (self.binding, self.pairs, self.scope, self.selection);
        let (kind, format) = down_kind_format(self.weights, selection)?;
        let selections = self.free_selections(down)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let adaptive_workspace = uses_adaptive(cache) && use_direct_packets(cache);
        let matrix = cache.matrix(binding, self.weights, selection, MoeMatrixRole::Down)?;
        let outputs = scope.project_columns(
            &selections,
            |out, cancel| {
                let input = hidden_buffer(hidden)?;
                let args = DownArgs { kind, format, input, hidden_values, selections: &selections };
                if adaptive_workspace {
                    return self.down_in_workspace(matrix, &args, out, cancel);
                }
                self.down_plain(matrix, &args, out, cancel)
            },
            cancelled,
        )?;
        self.store_outputs(outputs, down)
    }

    /// One Down selection per pair; every destination cell must still be empty.
    fn free_selections(&self, down: &[[Option<ActualDown<'ctx>>; K]]) -> Result<Vec<DownSelection>> {
        let mut selections = Vec::new();
        selections.try_reserve_exact(self.pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in self.pairs {
            if down[pair.row][pair.slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            selections.push(DownSelection::Routed(pair.slot));
        }
        Ok(selections)
    }

    fn store_outputs(
        &self,
        outputs: Vec<RetainedDown<'ctx>>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
    ) -> Result<()> {
        if outputs.len() != self.pairs.len() {
            return Err(Error::IdentityMismatch);
        }
        for (output, pair) in outputs.into_iter().zip(self.pairs) {
            down[pair.row][pair.slot] = Some(ActualDown {
                origin: Rc::clone(&self.origins[pair.row]),
                selection: MoeExpertSelection::Routed { slot: pair.slot },
                output,
            });
        }
        Ok(())
    }

    /// A drained numerical refusal releases the exclusive
    /// workspace loan after the same ascending-row replay.
    fn down_in_workspace(
        &self,
        matrix: CachedMoeMatrix<'_, '_>,
        args: &DownArgs<'_, 'ctx>,
        out: &mut DeviceBuffer<'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, pairs, scope) = (self.context, self.pairs, self.scope);
        scope.with_workspace(|workspace| {
            let columns = DownColumns { total: pairs.len(), format: args.format };
            let result = launch_down_in_workspace(workspace, matrix, args.input, out, columns)?;
            down_outcome(result, || {
                let hidden_values = args.refusal_values(pairs.len())?;
                let projection = DownProjection { kind: args.kind, format: args.format, matrix };
                let replay = RefusalReplay { hidden_values: &hidden_values, selections: args.selections };
                ordered_down_refusal(context, projection, replay, scope, cancel)
            })
        })
    }

    /// A later column's quantizer refusal must not overtake an earlier column's original Down NonFinite. No grouped
    /// projection ran and these private outputs are discarded. Replay only this numerical refusal in original row
    /// order using the exact finite hidden values already read back.
    fn down_plain(
        &self,
        matrix: CachedMoeMatrix<'_, '_>,
        args: &DownArgs<'_, 'ctx>,
        out: &mut DeviceBuffer<'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, pairs, scope) = (self.context, self.pairs, self.scope);
        let columns = DownColumns { total: pairs.len(), format: args.format };
        let result = launch_down_plain(context, matrix, args.input, out, columns)?;
        down_outcome(result, || {
            let hidden_values = args.refusal_values(pairs.len())?;
            let projection = DownProjection { kind: args.kind, format: args.format, matrix };
            let replay = RefusalReplay { hidden_values: &hidden_values, selections: args.selections };
            ordered_down_refusal(context, projection, replay, scope, cancel)
        })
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
