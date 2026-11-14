//! Plain device path (no source fence) that projects one expert group into its row slot packets: Gate and Up, SwiGLU,
//! grouped Down, then copy of the Down columns into each row's packet. Defines the group and run descriptors the
//! direct and source paths share. Origins of all rows are validated before any packet is mutably loaned, and every
//! group buffer is closed whatever the outcome.

use super::direct_packets_fns::PacketRun;
use super::project_group_shared_fns::*;
use super::{
    ActualSlotPacket, CachedMoeMatrix, ChunkFfnRow, Context, DeviceBuffer, DownColumns, DownOrigin, DownScope,
    DownSelection, Error, FF, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole,
    MoeWeightCache, PacketGroupMembers, Pair, QwenChunkTxn, Rc, Result, RoutedFormat, RoutedGateUpQ8, Stage,
    TransportBuffer, binding_error, download_f32, driver_error, ordered_down_refusal, validate_packet_pairs,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::direct_gpu;

impl<'ctx> PacketRun<'_, '_, 'ctx, '_, '_, '_> {
    /// Project one expert group of the batch through the plain device path (no source fence), filling the slot
    /// packets of its rows; the group buffers are closed whatever the outcome.
    pub(super) fn project_group_direct(
        &self,
        pairs: &[Pair],
        cache: &mut MoeWeightCache<'_>,
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<()> {
        let members = PacketGroupMembers { rows: self.rows, pairs, origins: self.origins };
        validate_packet_pairs(run.actual, self.binding, members, run.packets)?;
        let first = pairs[0];
        let weights = &self.rows[first.row].row().weights;
        let selection = MoeExpertSelection::Routed { slot: first.slot };
        let group = DirectGroup {
            context: self.context,
            binding: self.binding,
            rows: self.rows,
            pairs,
            scope: self.scope,
            origins: self.origins,
            weights,
            selection,
        };
        group.check_descriptors()?;
        let mut buffers = GroupBuffers::default();
        let operation = group.run(cache, self.prepared, run, &mut buffers);
        self.scope.record(&operation);
        let GroupBuffers { gate, up, hidden } = buffers;
        operation.and(close_group_buffers(hidden, up, gate))
    }
}

/// The Down matrix of a group: its kind, the routed format it is stored in and the cached matrix itself.
#[derive(Clone, Copy)]
pub(super) struct DownProjection<'a> {
    pub(super) kind: MoeMatrixKind,
    pub(super) format: RoutedFormat,
    pub(super) matrix: CachedMoeMatrix<'a, 'a>,
}
/// The chunk transaction, the slot packets a group fills and the cancellation poll of one direct run.
pub(super) struct DirectRun<'a, 'session, 'driver, 'ctx, C> {
    pub(super) actual: &'a QwenChunkTxn<'session, 'driver>,
    pub(super) packets: &'a mut [ActualSlotPacket<'ctx>],
    pub(super) cancelled: &'a mut C,
}
/// The transport buffers a direct group allocates in turn: Gate, Up and the activated hidden rows.
#[derive(Default)]
pub(super) struct GroupBuffers<'ctx> {
    pub(super) gate: Option<TransportBuffer<'ctx>>,
    pub(super) up: Option<TransportBuffer<'ctx>>,
    pub(super) hidden: Option<TransportBuffer<'ctx>>,
}
/// The activated hidden rows of a group: the device transport buffer and its finite host copy.
struct SwigluHidden<'a, 'ctx> {
    buffer: &'a Option<TransportBuffer<'ctx>>,
    values: &'a [f32],
}
/// The device buffers of one grouped Down launch: the hidden activations read and the output written.
pub(super) struct DownBuffers<'a, 'ctx> {
    pub(super) input: &'a DeviceBuffer<'ctx>,
    pub(super) out: &'a mut DeviceBuffer<'ctx>,
}
/// What the ordered replay of a numerical Q8 refusal reads: the finite hidden values and the Down selections.
#[derive(Clone, Copy)]
pub(super) struct RefusalReplay<'a> {
    pub(super) hidden_values: &'a [f32],
    pub(super) selections: &'a [DownSelection],
}

/// The identity of one direct group: one expert, its row/slot pairs and the actual row origins.
#[derive(Clone, Copy)]
pub(super) struct DirectGroup<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) pairs: &'a [Pair],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origins: &'a [Rc<DownOrigin>],
    pub(super) weights: &'a MoeExpertWeights,
    pub(super) selection: MoeExpertSelection,
}

impl<'a, 'ctx> DirectGroup<'a, 'ctx> {
    /// All three native matrix descriptors must match before a cache mutation.
    fn check_descriptors(&self) -> Result<()> {
        check_group_descriptors(self.binding, self.rows, self.pairs, self.weights, self.selection)
    }

    fn run(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        buffers: &mut GroupBuffers<'ctx>,
    ) -> Result<()> {
        let DirectRun { actual, packets, cancelled } = run;
        self.project_gate_up(cache, prepared, cancelled, buffers)?;
        let GroupBuffers { gate, up, hidden } = buffers;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let hidden_values = self.swiglu_hidden(gate, up, hidden)?;
        let hidden = SwigluHidden { buffer: hidden, values: &hidden_values };
        self.project_down(cache, DirectRun { actual, packets, cancelled }, hidden)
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
        let (binding, pairs, selection) = (self.binding, self.pairs, self.selection);
        let format = gate_up_format(self.weights, selection, role)?;
        *output = Some(self.scope.allocate(pairs.len() * FF * 4)?);
        let grouped = output.as_mut().ok_or(Error::IdentityMismatch)?;
        let matrix = cache.matrix(binding, self.weights, selection, role)?;
        gate_up_plain(self.context, matrix, refs, grouped, format)?;
        // Preserve the original finite Gate then Up stage boundary. No
        // per-column transfer or ownership reconstruction occurs here.
        download_f32(grouped.buffer()?, pairs.len() * FF)?;
        Ok(())
    }

    fn swiglu_hidden(
        &self,
        gate: &Option<TransportBuffer<'ctx>>,
        up: &Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<Box<[f32]>> {
        swiglu_into_hidden(self.context, self.scope, GateUpColumns { gate, up }, hidden, self.pairs.len())?;
        download_f32(hidden_buffer(hidden)?, self.pairs.len() * FF)
    }

    fn project_down(
        &self,
        cache: &mut MoeWeightCache<'_>,
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
        hidden: SwigluHidden<'_, 'ctx>,
    ) -> Result<()> {
        let DirectRun { actual, packets, cancelled } = run;
        let SwigluHidden { buffer: hidden, values: hidden_values } = hidden;
        let (binding, pairs, selection) = (self.binding, self.pairs, self.selection);
        let kind = self.weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
        let format = down_format(kind)?;
        let selections = self.packet_selections(packets)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let matrix = cache.matrix(binding, self.weights, selection, MoeMatrixRole::Down)?;
        self.scope.project_columns_direct(
            &selections,
            |out, cancel| {
                let input = hidden_buffer(hidden)?;
                let projection = DownProjection { kind, format, matrix };
                let replay = RefusalReplay { hidden_values, selections: &selections };
                self.down_columns(projection, DownBuffers { input, out }, replay, cancel)
            },
            |source, cancel| self.copy_down_to_packets(actual, packets, source, cancel),
            cancelled,
        )?;
        Ok(())
    }

    /// A later column's quantizer refusal must not overtake an earlier column's original Down NonFinite. No grouped
    /// projection ran and these private outputs are discarded. Replay only this numerical refusal in original row
    /// order using the exact finite hidden values already read back.
    fn down_columns(
        &self,
        projection: DownProjection<'_>,
        buffers: DownBuffers<'_, 'ctx>,
        replay: RefusalReplay<'_>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let DownProjection { format, matrix, .. } = projection;
        let DownBuffers { input, out } = buffers;
        let columns = DownColumns { total: self.pairs.len(), format };
        let result = launch_down_plain(self.context, matrix, input, out, columns)?;
        down_outcome(result, || ordered_down_refusal(self.context, projection, replay, self.scope, cancel))
    }

    /// Private grouping has one pair per actual row, in ascending row order. Validate all row origins before
    /// mutable loans.
    fn copy_down_to_packets(
        &self,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        source: &DeviceBuffer<'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, binding, pairs) = (self.context, self.binding, self.pairs);
        let members = PacketGroupMembers { rows: self.rows, pairs, origins: self.origins };
        validate_packet_pairs(actual, binding, members, packets)?;
        let mut targets = packet_targets(pairs, packets)?;
        super::super::moe_down::ResidentPackedDown::copy_group_with(self.scope, &mut targets, |copies| {
            context.copy_routed_down_columns_to_slots(source, pairs.len(), copies).map_err(driver_error)?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            direct_gpu::copy_completed();
            if cancel() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.validate_completed_rows(actual)
        })
    }

    /// One Down selection per pair after every packet matches its row origin.
    pub(super) fn packet_selections(&self, packets: &[ActualSlotPacket<'ctx>]) -> Result<Vec<DownSelection>> {
        let mut selections = Vec::new();
        selections.try_reserve_exact(self.pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in self.pairs {
            let identity = self.rows[pair.row].row().route.identity();
            packets[pair.row].validate(&self.origins[pair.row], self.binding, identity)?;
            selections.push(DownSelection::Routed(pair.slot));
        }
        Ok(selections)
    }

    /// Actual immutable row/binding/selection remains current
    /// after completion, before any coverage is published.
    pub(super) fn validate_completed_rows(&self, actual: &QwenChunkTxn<'_, '_>) -> Result<()> {
        let (binding, rows, origins) = (self.binding, self.rows, self.origins);
        for pair in self.pairs {
            actual.validate_ffn_row(
                actual.micro_row_index(pair.row)?,
                rows[pair.row].row().route.identity().layer(),
                &rows[pair.row],
            )?;
            let row = rows[pair.row].row();
            let id = row.route.identity();
            row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
            if !origins[pair.row].binding.matches(&binding.identity()) || origins[pair.row].identity != id {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
}
