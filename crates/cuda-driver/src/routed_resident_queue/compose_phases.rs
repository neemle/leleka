//! STRA-338 size: the phases of `RoutedResidentQueue::compose`, extracted in call order.

use super::{
    Command, DeviceBuffer, Error, FixedOperation, ProjectionKind, ProjectionSpec, Q8, Result, RoutedFormat,
    RoutedGateUpQ8, RoutedResidentQueue, RoutedResidentWeights, STATUS, TABLE, combine, ffi, gu_operation,
    projection_shape, scan,
};

/// Device spans of one routed-resident compose.
pub(super) struct ComposeSpans {
    pub(super) t: usize,
    pub(super) wh: [ffi::BufferHandle; 3],
    pub(super) outputs: [ffi::BufferHandle; 4],
    pub(super) table: ffi::BufferHandle,
    pub(super) q8: ffi::BufferHandle,
    pub(super) flags: [ffi::BufferHandle; 5],
}

/// Host buffers of one compose; leaked on an uncertain drain.
pub(super) struct ComposeHostBuffers {
    pub(super) commands: Vec<Command>,
    pub(super) pointers: Vec<u8>,
    pub(super) staging: Vec<u8>,
}

/// The two gate/up kernels' operations and the down kernel's, from the weight formats.
pub(super) fn compose_operations(
    weights: &RoutedResidentWeights<'_, '_>,
    t: usize,
) -> Result<([FixedOperation; 2], FixedOperation)> {
    if !(1..=64).contains(&t) {
        return Err(Error::InvalidProjectionShape);
    }
    let ops = [gu_operation(weights.gu_formats[0], t)?, gu_operation(weights.gu_formats[1], t)?];
    let down_op = match weights.down_format {
        RoutedFormat::IQ4_NL => FixedOperation::GroupedDownIq4,
        RoutedFormat::Q2_0 => FixedOperation::GroupedDownQ2,
        _ => return Err(Error::UnsupportedProjection),
    };
    Ok((ops, down_op))
}

/// Output `i` must not overlap any weight or an earlier output.
fn check_outputs_clear(
    outputs: &[ffi::BufferHandle; 4],
    sizes: &[usize; 4],
    wh: &[ffi::BufferHandle; 3],
    weight_bytes: [usize; 3],
) -> Result<()> {
    for (i, &out) in outputs.iter().enumerate() {
        for (&weight, bytes) in wh.iter().zip(weight_bytes) {
            if out.overlaps(sizes[i], weight, bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for j in 0..i {
            if out.overlaps(sizes[i], outputs[j], sizes[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}

impl<'ctx> RoutedResidentQueue<'ctx> {
    /// All device spans of a compose and the column pointer table, each admitted against the internal buffers.
    pub(super) fn compose_spans(
        &self,
        (weights, columns): (&RoutedResidentWeights<'_, '_>, &[&RoutedGateUpQ8<'_>]),
        outs: [&DeviceBuffer<'_>; 4],
        internal: [ffi::BufferHandle; 3],
    ) -> Result<(ComposeSpans, Vec<u8>)> {
        let t = columns.len();
        let wh = self.weight_handles(weights, internal)?;
        let weight_bytes = [weights.gate.bytes, weights.up.bytes, weights.down.bytes];
        let (outputs, sizes) = self.output_handles(outs, (t, internal), (&wh, weight_bytes))?;
        let pointers = self.column_pointers(columns, (&outputs, &sizes), internal)?;
        Ok((ComposeSpans::new(t, (wh, outputs), internal)?, pointers))
    }

    fn weight_handles(
        &self,
        weights: &RoutedResidentWeights<'_, '_>,
        internal: [ffi::BufferHandle; 3],
    ) -> Result<[ffi::BufferHandle; 3]> {
        let mut wh = [None; 3];
        for (i, (buffer, format, rows, cols)) in [
            (weights.gate, weights.gu_formats[0], 640, 2560),
            (weights.up, weights.gu_formats[1], 640, 2560),
            (weights.down, weights.down_format, 2560, 640),
        ]
        .into_iter()
        .enumerate()
        {
            let kind = ProjectionKind::Routed(format);
            let shape = projection_shape(ProjectionSpec { kind, rows, columns: cols })?;
            wh[i] = Some(self.input(buffer, shape.weight_bytes, kind.weight_alignment(), internal)?);
        }
        Ok(wh.map(|h| h.expect("three whole checked weights")))
    }

    /// The four output spans (gate, up, hidden, down) of `t` columns, each clear of the weights and of each other.
    pub(super) fn output_handles(
        &self,
        outs: [&DeviceBuffer<'_>; 4],
        (t, internal): (usize, [ffi::BufferHandle; 3]),
        (wh, weight_bytes): (&[ffi::BufferHandle; 3], [usize; 3]),
    ) -> Result<([ffi::BufferHandle; 4], [usize; 4])> {
        let outputs = [
            self.input(outs[0], t * 2560, 4, internal)?,
            self.input(outs[1], t * 2560, 4, internal)?,
            self.input(outs[2], t * 2560, 4, internal)?,
            self.input(outs[3], t * 10240, 4, internal)?,
        ];
        let sizes = [t * 2560, t * 2560, t * 2560, t * 10240];
        check_outputs_clear(&outputs, &sizes, wh, weight_bytes)?;
        Ok((outputs, sizes))
    }

    /// The little-endian table of the columns' Q8 scratch addresses; every column input must clear the outputs.
    pub(super) fn column_pointers(
        &self,
        columns: &[&RoutedGateUpQ8<'_>],
        (outputs, sizes): (&[ffi::BufferHandle; 4], &[usize; 4]),
        internal: [ffi::BufferHandle; 3],
    ) -> Result<Vec<u8>> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(columns.len() * 8).map_err(|_| Error::HostAllocation)?;
        for column in columns {
            let scratch = column.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            let activation = self.input(column.activation, 10240, 4, internal)?;
            let q8 = self.input(scratch, 2880, 4, internal)?;
            if self.context.common_quantizer.get().is_none() {
                return Err(Error::InvalidProjectionShape);
            }
            for (input, size) in [(activation, 10240), (q8, 2880)] {
                if outputs.iter().zip(sizes).any(|(out, bytes)| out.overlaps(*bytes, input, size)) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            pointers.extend_from_slice(&q8.qwen_address().to_le_bytes());
        }
        Ok(pointers)
    }

    /// The five fixed kernels, looked up under the context guard; a failed pop poisons the queue.
    pub(super) fn compose_kernels(
        &mut self,
        ops: [FixedOperation; 2],
        down_op: FixedOperation,
    ) -> Result<[ffi::FunctionHandle; 5]> {
        self.finite.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let kernels = self.lookup_kernels(ops, down_op);
        let pop = guard.finish();
        if pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        combine(kernels, pop)
    }

    fn lookup_kernels(&self, ops: [FixedOperation; 2], down_op: FixedOperation) -> Result<[ffi::FunctionHandle; 5]> {
        Ok([
            self.context.fixed_kernel(ops[0])?.function,
            self.context.fixed_kernel(ops[1])?.function,
            self.context.fixed_kernel(FixedOperation::GroupedSwiglu)?.function,
            self.context.fixed_kernel(FixedOperation::CommonQuantize)?.function,
            self.context.fixed_kernel(down_op)?.function,
        ])
    }

    /// Ten commands include reset plus every original producer/finite scan.
    pub(super) fn compose_commands(
        &self,
        sp: &ComposeSpans,
        kernels: [ffi::FunctionHandle; 5],
        status: ffi::BufferHandle,
    ) -> Result<Vec<Command>> {
        let finite = self.finite.ok_or(Error::ContextPoisoned)?;
        let (t, wh, outputs, table, flags) = (sp.t, &sp.wh, &sp.outputs, sp.table, &sp.flags);
        let mut commands = Vec::new();
        commands.try_reserve_exact(10).map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Finite(finite[0], 5, ffi::MmqResidentArguments::zero(status, 5)));
        let gate = ffi::ProjectionArguments::new(wh[0], table, outputs[0], 640, 2560);
        commands.push(Command::Gu(kernels[0], t as u32, gate));
        commands.push(scan(finite[1], outputs[0], flags[0], (640 * t) as u32));
        let up = ffi::ProjectionArguments::new(wh[1], table, outputs[1], 640, 2560);
        commands.push(Command::Gu(kernels[1], t as u32, up));
        commands.push(scan(finite[1], outputs[1], flags[1], (640 * t) as u32));
        let swiglu = ffi::ProjectionArguments::new(outputs[0], outputs[1], outputs[2], 640, 640);
        commands.push(Command::Swiglu(kernels[2], t as u32, swiglu));
        commands.push(scan(finite[1], outputs[2], flags[2], (640 * t) as u32));
        let quant = ffi::Q8QuantizeArguments::new(outputs[2], sp.q8, flags[3], (640 * t) as u32);
        commands.push(Command::Quant(kernels[3], (640 * t).div_ceil(256) as u32, quant));
        let down = ffi::ProjectionArguments::new(wh[2], sp.q8, outputs[3], 2560, 640);
        commands.push(Command::Down(kernels[4], t as u32, down));
        commands.push(scan(finite[1], outputs[3], flags[4], (2560 * t) as u32));
        Ok(commands)
    }

    /// Uploads the column table, launches every command and reads the five status words back.
    pub(super) fn drain_compose(
        &mut self,
        (table, status): (ffi::BufferHandle, ffi::BufferHandle),
        mut bufs: ComposeHostBuffers,
    ) -> Result<[u32; 5]> {
        let guard = self.context.enter()?;
        let operation = self.drain_ops(table, status, &mut bufs);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            // Real host ABI/staging owners and all device buffers remain retained
            // by poison; no receipt exists for unknown completion.
            std::mem::forget(bufs);
            return combine(combine(operation, sync), pop).map(|()| unreachable!("uncertain drain"));
        }
        combine(combine(operation, sync), pop)?;
        let mut result = [0; 5];
        for (value, bytes) in result.iter_mut().zip(bufs.staging.as_chunks::<4>().0) {
            *value = u32::from_le_bytes(*bytes);
        }
        Ok(result)
    }

    fn drain_ops(
        &self,
        table: ffi::BufferHandle,
        status: ffi::BufferHandle,
        bufs: &mut ComposeHostBuffers,
    ) -> Result<()> {
        self.context.driver.api.copy_from(table, &bufs.pointers)?;
        for command in &mut bufs.commands {
            command.launch(self.context)?;
        }
        self.context.driver.api.copy_to(status, &mut bufs.staging)
    }

    /// A status word above its bound is a failed numeric witness and fails the queue.
    pub(super) fn check_witness(&mut self, result: [u32; 5]) -> Result<()> {
        if result.iter().enumerate().any(|(i, &v)| if i == 3 { v > 3 } else { v > 1 }) {
            self.failed = true;
            self.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("routed resident numeric witness"));
        }
        Ok(())
    }
}

/// The zeroed host staging of the five status words.
pub(super) fn zeroed_staging() -> Result<Vec<u8>> {
    let mut staging = Vec::new();
    staging.try_reserve_exact(STATUS).map_err(|_| Error::HostAllocation)?;
    staging.resize(STATUS, 0);
    Ok(staging)
}

impl ComposeSpans {
    pub(super) fn new(
        t: usize,
        (wh, outputs): ([ffi::BufferHandle; 3], [ffi::BufferHandle; 4]),
        internal: [ffi::BufferHandle; 3],
    ) -> Result<Self> {
        let table = internal[0].checked_subspan(TABLE, 0, t * 8)?;
        table.validate_projection_extent(t * 8, 8)?;
        let q8 = internal[1].checked_subspan(Q8, 0, t * 720)?;
        q8.validate_projection_extent(t * 720, 4)?;
        let flags: [ffi::BufferHandle; 5] =
            std::array::from_fn(|i| internal[2].checked_subspan(STATUS, i * 4, 4).expect("five fixed checked words"));
        Ok(Self { t, wh, outputs, table, q8, flags })
    }
}
