//! Closed routed resident pipeline, using only the original grouped kernels.
//! Completion is a drained real-buffer loan, never a session/row certificate.
use super::*;

const TABLE: usize = 512;
const Q8: usize = 46_080;
const STATUS: usize = 20;
const CHARGE: usize = TABLE + Q8 + STATUS;
const RESERVE: usize = 128 * 1024 * 1024;

pub struct RoutedResidentWeights<'a, 'buffer> {
    pub gate: &'a DeviceBuffer<'buffer>,
    pub up: &'a DeviceBuffer<'buffer>,
    pub down: &'a DeviceBuffer<'buffer>,
    pub gu_formats: [RoutedFormat; 2],
    pub down_format: RoutedFormat,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedResidentRefusal {
    Gate,
    Up,
    Hidden,
    DownQuant,
    Down,
}

pub struct RoutedResidentQueue<'ctx> {
    context: &'ctx Context<'ctx>,
    table: Option<DeviceBuffer<'ctx>>,
    q8: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    finite: Option<[ffi::FunctionHandle; 2]>,
    failed: bool,
}
/// All four real output loans and all borrowed inputs remain scoped until drain.
/// DownQuant requires the runtime's unchanged ascending-row numerical replay.
pub struct RoutedResidentCompletion<'loan, 'buffer, 'ctx> {
    owner: &'loan mut RoutedResidentQueue<'ctx>,
    hidden: &'loan DeviceBuffer<'buffer>,
    down: &'loan DeviceBuffer<'buffer>,
    flags: [u32; 5],
}
impl<'loan, 'buffer, 'ctx> RoutedResidentCompletion<'loan, 'buffer, 'ctx> {
    pub fn numerical_refusal(&self) -> Option<RoutedResidentRefusal> {
        [
            RoutedResidentRefusal::Gate,
            RoutedResidentRefusal::Up,
            RoutedResidentRefusal::Hidden,
            RoutedResidentRefusal::DownQuant,
            RoutedResidentRefusal::Down,
        ]
        .into_iter()
        .zip(self.flags)
        .find_map(|(stage, flag)| (flag != 0).then_some(stage))
    }
    pub fn completed_hidden(&self) -> Option<&DeviceBuffer<'buffer>> {
        (!self.owner.is_failed() && self.flags[..3] == [0; 3]).then_some(self.hidden)
    }
    pub fn completed_down(&self) -> Option<&DeviceBuffer<'buffer>> {
        (!self.owner.is_failed() && self.numerical_refusal().is_none()).then_some(self.down)
    }
}
impl<'ctx> Context<'ctx> {
    pub fn routed_resident_queue(&'ctx self) -> Result<RoutedResidentQueue<'ctx>> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if self
            .allocated
            .get()
            .checked_add(CHARGE)
            .is_none_or(|v| v > self.budget)
            || self.memory_info()?.0 < CHARGE + RESERVE
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = RoutedResidentQueue {
            context: self,
            table: None,
            q8: None,
            status: None,
            module: None,
            finite: None,
            failed: false,
        };
        let operation = (|| {
            owner.table = Some(self.allocate(TABLE)?);
            owner.q8 = Some(self.allocate(Q8)?);
            owner.status = Some(self.allocate(STATUS)?);
            let guard = self.enter()?;
            let load = (|| {
                // Original modules are actor-owned/cached. Warm them before lazy fills.
                for operation in [
                    FixedOperation::GroupedIq3,
                    FixedOperation::GroupedIq2,
                    FixedOperation::GroupedIq3S,
                    FixedOperation::GroupedIq3SNc4,
                    FixedOperation::GroupedIq4Xs,
                    FixedOperation::GroupedIq4XsNc4,
                    FixedOperation::GroupedSwiglu,
                    FixedOperation::CommonQuantize,
                    FixedOperation::GroupedDownIq4,
                    FixedOperation::GroupedDownQ2,
                ] {
                    self.fixed_kernel(operation)?;
                }
                let module = self.driver.api.load_mmq_resident()?;
                owner.module = Some(module);
                owner.finite = Some([
                    self.driver.api.mmq_resident_function(module, 0)?,
                    self.driver.api.mmq_resident_function(module, 1)?,
                ]);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                self.poisoned.set(true);
            }
            combine(load, pop)?;
            owner.handles()?;
            if self.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        match operation {
            Ok(()) => Ok(owner),
            Err(primary) => combine(Err(primary), owner.close()),
        }
    }
}
impl<'ctx> RoutedResidentQueue<'ctx> {
    pub fn allocated_bytes(&self) -> usize {
        [&self.table, &self.q8, &self.status]
            .into_iter()
            .filter_map(Option::as_ref)
            .map(DeviceBuffer::len)
            .sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    fn handles(&self) -> Result<[ffi::BufferHandle; 3]> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let mut out: [Option<ffi::BufferHandle>; 3] = [None; 3];
        for (i, (buffer, size, align)) in [
            (&self.table, TABLE, 8),
            (&self.q8, Q8, 4),
            (&self.status, STATUS, 4),
        ]
        .into_iter()
        .enumerate()
        {
            let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            if !std::ptr::eq(buffer.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != size {
                return Err(Error::InvalidProjectionShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(size, align)?;
            for (j, prior) in out.iter().enumerate().take(i) {
                let bytes = [TABLE, Q8, STATUS][j];
                if handle.overlaps(size, prior.ok_or(Error::ContextPoisoned)?, bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            out[i] = Some(handle);
        }
        Ok(out.map(|h| h.expect("three validated whole owners")))
    }
    fn input(
        &self,
        buffer: &DeviceBuffer<'_>,
        bytes: usize,
        alignment: u64,
        internal: [ffi::BufferHandle; 3],
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::InvalidProjectionShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, alignment)?;
        for (scratch, size) in internal.into_iter().zip([TABLE, Q8, STATUS]) {
            if handle.overlaps(bytes, scratch, size) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }
    /// Every shape/format/owner/alias and all fallible host preparation precede
    /// the first write. Later transport failure conservatively outranks flags.
    #[allow(clippy::too_many_arguments)]
    pub fn compose<'loan, 'buffer>(
        &'loan mut self,
        weights: RoutedResidentWeights<'loan, '_>,
        columns: &'loan [&'loan RoutedGateUpQ8<'_>],
        gate: &'loan mut DeviceBuffer<'buffer>,
        up: &'loan mut DeviceBuffer<'buffer>,
        hidden: &'loan mut DeviceBuffer<'buffer>,
        down: &'loan mut DeviceBuffer<'buffer>,
    ) -> Result<RoutedResidentCompletion<'loan, 'buffer, 'ctx>> {
        let internal = self.handles()?;
        let t = columns.len();
        if !(1..=64).contains(&t) {
            return Err(Error::InvalidProjectionShape);
        }
        let ops = [
            gu_operation(weights.gu_formats[0], t)?,
            gu_operation(weights.gu_formats[1], t)?,
        ];
        let down_op = match weights.down_format {
            RoutedFormat::IQ4_NL => FixedOperation::GroupedDownIq4,
            RoutedFormat::Q2_0 => FixedOperation::GroupedDownQ2,
            _ => return Err(Error::UnsupportedProjection),
        };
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
            let shape = projection_shape(ProjectionSpec {
                kind,
                rows,
                columns: cols,
            })?;
            wh[i] = Some(self.input(
                buffer,
                shape.weight_bytes,
                kind.weight_alignment(),
                internal,
            )?);
        }
        let wh = wh.map(|h| h.expect("three whole checked weights"));
        let outputs = [
            self.input(gate, t * 2560, 4, internal)?,
            self.input(up, t * 2560, 4, internal)?,
            self.input(hidden, t * 2560, 4, internal)?,
            self.input(down, t * 10240, 4, internal)?,
        ];
        let output_sizes = [t * 2560, t * 2560, t * 2560, t * 10240];
        for (i, &out) in outputs.iter().enumerate() {
            for (&weight, bytes) in
                wh.iter()
                    .zip([weights.gate.bytes, weights.up.bytes, weights.down.bytes])
            {
                if out.overlaps(output_sizes[i], weight, bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for j in 0..i {
                if out.overlaps(output_sizes[i], outputs[j], output_sizes[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(t * 8)
            .map_err(|_| Error::HostAllocation)?;
        for column in columns {
            let scratch = column.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            let activation = self.input(column.activation, 10240, 4, internal)?;
            let q8 = self.input(scratch, 2880, 4, internal)?;
            if self.context.common_quantizer.get().is_none() {
                return Err(Error::InvalidProjectionShape);
            }
            for (input, size) in [(activation, 10240), (q8, 2880)] {
                for (out, bytes) in outputs.into_iter().zip(output_sizes) {
                    if out.overlaps(bytes, input, size) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
            }
            pointers.extend_from_slice(&q8.qwen_address().to_le_bytes());
        }
        let table = internal[0].checked_subspan(TABLE, 0, t * 8)?;
        table.validate_projection_extent(t * 8, 8)?;
        let q8 = internal[1].checked_subspan(Q8, 0, t * 720)?;
        q8.validate_projection_extent(t * 720, 4)?;
        let flags: [ffi::BufferHandle; 5] = std::array::from_fn(|i| {
            internal[2]
                .checked_subspan(STATUS, i * 4, 4)
                .expect("five fixed checked words")
        });
        let finite = self.finite.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let kernels = (|| {
            Ok([
                self.context.fixed_kernel(ops[0])?.function,
                self.context.fixed_kernel(ops[1])?.function,
                self.context
                    .fixed_kernel(FixedOperation::GroupedSwiglu)?
                    .function,
                self.context
                    .fixed_kernel(FixedOperation::CommonQuantize)?
                    .function,
                self.context.fixed_kernel(down_op)?.function,
            ])
        })();
        let pop = guard.finish();
        if pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        let kernels = combine(kernels, pop)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(10)
            .map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Finite(
            finite[0],
            5,
            ffi::MmqResidentArguments::zero(internal[2], 5),
        ));
        commands.push(Command::Gu(
            kernels[0],
            t as u32,
            ffi::ProjectionArguments::new(wh[0], table, outputs[0], 640, 2560),
        ));
        commands.push(scan(finite[1], outputs[0], flags[0], (640 * t) as u32));
        commands.push(Command::Gu(
            kernels[1],
            t as u32,
            ffi::ProjectionArguments::new(wh[1], table, outputs[1], 640, 2560),
        ));
        commands.push(scan(finite[1], outputs[1], flags[1], (640 * t) as u32));
        commands.push(Command::Swiglu(
            kernels[2],
            t as u32,
            ffi::ProjectionArguments::new(outputs[0], outputs[1], outputs[2], 640, 640),
        ));
        commands.push(scan(finite[1], outputs[2], flags[2], (640 * t) as u32));
        commands.push(Command::Quant(
            kernels[3],
            (640 * t).div_ceil(256) as u32,
            ffi::Q8QuantizeArguments::new(outputs[2], q8, flags[3], (640 * t) as u32),
        ));
        commands.push(Command::Down(
            kernels[4],
            t as u32,
            ffi::ProjectionArguments::new(wh[2], q8, outputs[3], 2560, 640),
        ));
        commands.push(scan(finite[1], outputs[3], flags[4], (2560 * t) as u32));
        // Ten commands include reset plus every original producer/finite scan.
        let mut staging = Vec::new();
        staging
            .try_reserve_exact(STATUS)
            .map_err(|_| Error::HostAllocation)?;
        staging.resize(STATUS, 0);
        let guard = self.context.enter()?;
        let mut operation = self.context.driver.api.copy_from(table, &pointers);
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(self.context);
        }
        if operation.is_ok() {
            operation = self.context.driver.api.copy_to(internal[2], &mut staging);
        }
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            // Real host ABI/staging owners and all device buffers remain retained
            // by poison; no receipt exists for unknown completion.
            std::mem::forget((commands, pointers, staging));
            return combine(combine(operation, sync), pop)
                .map(|()| unreachable!("uncertain drain"));
        }
        combine(combine(operation, sync), pop)?;
        let mut result = [0; 5];
        for (value, bytes) in result.iter_mut().zip(staging.as_chunks::<4>().0) {
            *value = u32::from_le_bytes(*bytes);
        }
        if result
            .iter()
            .enumerate()
            .any(|(i, &v)| if i == 3 { v > 3 } else { v > 1 })
        {
            self.failed = true;
            self.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("routed resident numeric witness"));
        }
        Ok(RoutedResidentCompletion {
            owner: self,
            hidden,
            down,
            flags: result,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.release()
    }
    fn release(&mut self) -> Result<()> {
        self.finite = None;
        let mut result = Ok(());
        for slot in [&mut self.status, &mut self.q8, &mut self.table] {
            if let Some(buffer) = slot.take() {
                let release = buffer.release();
                if release.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, release);
            }
        }
        if let Some(module) = self.module.take() {
            let unload = match self.context.enter() {
                Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
                Err(error) => Err(error),
            };
            if unload.is_err() {
                self.context.poisoned.set(true);
                std::mem::forget(Rc::clone(&self.context.driver.api));
            }
            result = combine(result, unload);
        }
        result
    }
}
impl Drop for RoutedResidentQueue<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
fn gu_operation(format: RoutedFormat, t: usize) -> Result<FixedOperation> {
    Ok(match format {
        RoutedFormat::IQ3_XXS => FixedOperation::GroupedIq3,
        RoutedFormat::IQ2_S => FixedOperation::GroupedIq2,
        RoutedFormat::IQ3_S if t > 1 => FixedOperation::GroupedIq3SNc4,
        RoutedFormat::IQ3_S => FixedOperation::GroupedIq3S,
        RoutedFormat::IQ4_XS if t > 1 => FixedOperation::GroupedIq4XsNc4,
        RoutedFormat::IQ4_XS => FixedOperation::GroupedIq4Xs,
        _ => return Err(Error::UnsupportedProjection),
    })
}
fn scan(
    f: ffi::FunctionHandle,
    input: ffi::BufferHandle,
    status: ffi::BufferHandle,
    words: u32,
) -> Command {
    Command::Finite(
        f,
        words,
        ffi::MmqResidentArguments::finite(input, status, 0, words, 0),
    )
}
enum Command {
    Finite(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Gu(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Swiglu(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Quant(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Down(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
}
impl Command {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Finite(f, words, args) => api.launch_mmq_resident(*f, *words, args),
            Self::Gu(f, t, args) => api.launch_grouped_projection(*f, 160, *t, args),
            Self::Swiglu(f, t, args) => api.launch_grouped_swiglu(*f, 5, *t, args),
            Self::Quant(f, grid, args) => api.launch_q8_quantize(*f, *grid, args),
            Self::Down(f, t, args) => api.launch_grouped_projection(*f, 640, *t, args),
        }
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "routed_resident_queue_gpu.rs"]
mod gpu;
