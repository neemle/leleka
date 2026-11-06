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
    let group = DirectGroup { context, binding, rows, pairs, scope, origins, weights, selection };
    group.check_descriptors()?;
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation = group.run(cache, prepared, actual, packets, cancelled, &mut gate, &mut up, &mut hidden);
    scope.record(&operation);
    operation.and(close_group_buffers(hidden, up, gate))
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

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        gate: &mut Option<TransportBuffer<'ctx>>,
        up: &mut Option<TransportBuffer<'ctx>>,
        hidden: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
        self.project_gate_up(cache, prepared, cancelled, gate, up)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let hidden_values = self.swiglu_hidden(gate, up, hidden)?;
        self.project_down(cache, actual, packets, cancelled, hidden, &hidden_values)
    }

    fn project_gate_up(
        &self,
        cache: &mut MoeWeightCache<'_>,
        prepared: &[RoutedGateUpQ8<'_>],
        cancelled: &mut impl FnMut() -> bool,
        gate: &mut Option<TransportBuffer<'ctx>>,
        up: &mut Option<TransportBuffer<'ctx>>,
    ) -> Result<()> {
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
        swiglu_into_hidden(self.context, self.scope, gate, up, hidden, self.pairs.len())?;
        download_f32(hidden_buffer(hidden)?, self.pairs.len() * FF)
    }

    fn project_down(
        &self,
        cache: &mut MoeWeightCache<'_>,
        actual: &QwenChunkTxn<'_, '_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        hidden: &Option<TransportBuffer<'ctx>>,
        hidden_values: &[f32],
    ) -> Result<()> {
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
                self.down_columns(kind, format, matrix, input, out, hidden_values, &selections, cancel)
            },
            |source, cancel| self.copy_down_to_packets(actual, packets, source, cancel),
            cancelled,
        )?;
        Ok(())
    }

    /// A later column's quantizer refusal must not overtake an earlier column's original Down NonFinite. No grouped
    /// projection ran and these private outputs are discarded. Replay only this numerical refusal in original row
    /// order using the exact finite hidden values already read back.
    #[allow(clippy::too_many_arguments)]
    fn down_columns(
        &self,
        kind: MoeMatrixKind,
        format: RoutedFormat,
        matrix: CachedMoeMatrix<'_, '_>,
        input: &DeviceBuffer<'ctx>,
        out: &mut DeviceBuffer<'ctx>,
        hidden_values: &[f32],
        selections: &[DownSelection],
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let result = launch_down_plain(self.context, matrix, input, out, self.pairs.len(), format)?;
        down_outcome(result, || {
            ordered_down_refusal(self.context, kind, matrix, hidden_values, selections, self.scope, cancel)
        })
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
        validate_packet_pairs(actual, binding, self.rows, pairs, self.origins, packets)?;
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

/// Allocate the Hidden columns and run the SwiGLU of the finished Gate and Up columns into them.
pub(super) fn swiglu_into_hidden<'ctx>(
    context: &Context<'ctx>,
    scope: &DownScope<'ctx>,
    gate: &Option<TransportBuffer<'ctx>>,
    up: &Option<TransportBuffer<'ctx>>,
    hidden: &mut Option<TransportBuffer<'ctx>>,
    columns: usize,
) -> Result<()> {
    *hidden = Some(scope.allocate(columns * FF * 4)?);
    context
        .moe_swiglu_columns(
            gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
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
    columns: usize,
    format: RoutedFormat,
) -> Result<std::result::Result<(), DriverError>> {
    Ok(match matrix {
        CachedMoeMatrix::Raw(raw) => workspace.project_down_columns(raw, input, out, columns, format),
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
    columns: usize,
    format: RoutedFormat,
) -> Result<std::result::Result<(), DriverError>> {
    Ok(match matrix {
        CachedMoeMatrix::Raw(raw) => context.project_routed_down_columns(raw, input, out, columns, format),
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != format {
                return Err(Error::IdentityMismatch);
            }
            owner.native_down_columns(input, u32::try_from(columns).map_err(|_| Error::Overflow)?, out)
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
