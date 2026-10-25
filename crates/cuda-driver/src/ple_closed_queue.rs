//! Same whole PLE operators in one completed, ordered finite-checked queue.
//! Completion owns real final readbacks; it has no session/row/history authority.
use super::*;

const SIZES: [usize; 14] = [
    10240, 40960, 368640, 40960, 10240, 40960, 40960, 16,
    40960, 40960, 40960, 368640, 40960, 40,
];
const CHARGE: usize = 1_085_496;
const RESERVE: usize = 128 * 1024 * 1024;
const OPS: [Operation; 6] = [Operation::Bf16, Operation::PleNorm,
    Operation::PleGate, Operation::PleBroadcast, Operation::PleConv, Operation::PleResidual];
const OUTPUTS: [usize; 10] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

pub struct PleClosedWeights<'a, 'buffer> {
    pub key: &'a DeviceBuffer<'buffer>,
    pub value: &'a DeviceBuffer<'buffer>,
    pub aux: [&'a DeviceBuffer<'buffer>; 4],
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleClosedRefusal { Key, Value, KeyNorm, QueryNorm, Gate, Gated, Normalized, Conv, History, Streams }
const REFUSALS: [PleClosedRefusal; 10] = [PleClosedRefusal::Key, PleClosedRefusal::Value,
    PleClosedRefusal::KeyNorm, PleClosedRefusal::QueryNorm, PleClosedRefusal::Gate,
    PleClosedRefusal::Gated, PleClosedRefusal::Normalized, PleClosedRefusal::Conv,
    PleClosedRefusal::History, PleClosedRefusal::Streams];

/// Fourteen exact whole owners; each call overwrites every actual role/status.
pub struct PleClosedQueue<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 14],
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 6]>,
    finite: Option<[ffi::FunctionHandle; 2]>,
    failed: bool,
}
pub type PleClosedParts = (Box<[f32]>, Box<[f32]>);

pub struct PleClosedCompletion<'loan, 'ctx> {
    owner: &'loan mut PleClosedQueue<'ctx>,
    flags: [u32; 10],
    streams: Box<[f32]>,
    history: Box<[f32]>,
}
impl PleClosedCompletion<'_, '_> {
    pub fn numerical_refusal(&self) -> Option<PleClosedRefusal> {
        self.flags.iter().zip(REFUSALS).find_map(|(flag, stage)| (*flag != 0).then_some(stage))
    }
    /// Only successful full-role finite completion exposes usable host state.
    pub fn into_parts(self) -> std::result::Result<PleClosedParts, PleClosedRefusal> {
        if let Some(error) = self.numerical_refusal() { return Err(error); }
        debug_assert!(!self.owner.is_failed());
        Ok((self.streams, self.history))
    }
}
impl Context<'_> {
    pub fn ple_closed_queue(&self) -> Result<PleClosedQueue<'_>> { PleClosedQueue::new(self) }
}
impl<'ctx> PleClosedQueue<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() { return Err(Error::ContextPoisoned); }
        for operation in OPS {
            qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?.validate(operation)?;
        }
        let required = CHARGE.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required { return Err(Error::BudgetExceeded); }
        let mut owner = Self { context, buffers: std::array::from_fn(|_| None), module: None,
            functions: None, finite: None, failed: false };
        let operation = (|| {
            for (i, bytes) in SIZES.into_iter().enumerate() { owner.buffers[i] = Some(context.allocate(bytes)?); }
            let guard = context.enter()?;
            let load = (|| {
                let mut functions = [None; 6];
                for (i, operation) in OPS.into_iter().enumerate() {
                    let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
                    functions[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
                }
                owner.functions = Some(functions.map(|f| f.expect("six admitted original PLE operators")));
                let module = context.driver.api.load_mmq_resident()?;
                owner.module = Some(module);
                owner.finite = Some([context.driver.api.mmq_resident_function(module, 0)?,
                    context.driver.api.mmq_resident_function(module, 1)?]);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() { context.poisoned.set(true); }
            combine(load, pop)?;
            owner.handles()?;
            if context.memory_info()?.0 < RESERVE { return Err(Error::BudgetExceeded); }
            Ok(())
        })();
        if let Err(error) = operation { return combine(Err(error), owner.close()); }
        Ok(owner)
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) { return Err(Error::ContextMismatch); }
        self.handles().map(|_| ())
    }
    pub fn allocated_bytes(&self) -> usize { self.buffers.iter().flatten().map(DeviceBuffer::len).sum() }
    pub fn is_failed(&self) -> bool { self.failed || self.context.is_poisoned() || self.context.handle.is_none() }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> { self.buffers[index].as_ref().ok_or(Error::ContextPoisoned) }
    fn handles(&self) -> Result<[ffi::BufferHandle; 14]> {
        if self.is_failed() || self.functions.is_none() || self.finite.is_none() { return Err(Error::ContextPoisoned); }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 14];
        for (i, bytes) in SIZES.into_iter().enumerate() {
            let buffer = self.buffer(i)?;
            if !std::ptr::eq(buffer.context, self.context) { return Err(Error::ContextMismatch); }
            if buffer.bytes != bytes { return Err(Error::InvalidQwenShape); }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(bytes, 4)?;
            for (j, other) in handles.iter().take(i).enumerate() {
                if handle.overlaps(bytes, *other, SIZES[j]) { return Err(Error::OutputAliasesInput); }
            }
            handles[i] = handle;
        }
        if self.context.allocated_bytes() > self.context.budget { return Err(Error::BudgetExceeded); }
        Ok(handles)
    }
    fn weight(&self, weight: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<()> {
        if !std::ptr::eq(weight.context, self.context) { return Err(Error::ContextMismatch); }
        if weight.bytes != bytes { return Err(Error::InvalidQwenShape); }
        let handle = weight.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, alignment)?;
        for (owned, count) in self.handles()?.into_iter().zip(SIZES) {
            if handle.overlaps(bytes, owned, count) { return Err(Error::OutputAliasesInput); }
        }
        Ok(())
    }
    fn qwen(&self, commands: &mut Vec<Command>, operation: Operation,
        buffers: &[&DeviceBuffer<'_>], layout: qwen_ffi::Layout) -> Result<()> {
        let (_, layout, handles) = admission(self.context, buffers, Admission {
            operation, layout: Ok(layout), asset: qwen_ffi::asset(operation), epsilon: 0.0, in_place: false })?;
        let index = OPS.iter().position(|op| *op == operation).ok_or(Error::UnsupportedQwenOperation)?;
        let function = self.functions.ok_or(Error::ContextPoisoned)?[index];
        commands.push(Command::Qwen(function, operation, Box::new(Arguments::with_layout(operation, layout, handles, 0.0))));
        Ok(())
    }
    fn scan(&self, commands: &mut Vec<Command>, role: usize) -> Result<()> {
        let handles = self.handles()?;
        let output = OUTPUTS[role];
        let status = handles[13].checked_subspan(40, role * 4, 4)?;
        let words = u32::try_from(SIZES[output] / 4).map_err(|_| Error::InvalidQwenShape)?;
        commands.push(Command::Guard(self.finite.ok_or(Error::ContextPoisoned)?[1], words,
            ffi::MmqResidentArguments::finite(handles[output], status, 0, words, 0)));
        Ok(())
    }
    /// All actual weights are borrowed through the completed drain. No source,
    /// history, position, phase or session authority can be minted by this API.
    pub fn compose<'loan>(&'loan mut self, weights: PleClosedWeights<'_, '_>,
        embedding: &[f32], streams: &[f32], history: &[f32]) -> Result<PleClosedCompletion<'loan, 'ctx>> {
        let handles = self.handles()?;
        for (values, words) in [(embedding, 2560), (streams, 10240), (history, 92160)] {
            if values.len() != words { return Err(Error::InvalidQwenShape); }
            if values.iter().any(|v| !v.is_finite()) { return Err(Error::InvalidDriverValue("PLE finite source")); }
        }
        self.weight(weights.key, 52_428_800, 2)?;
        self.weight(weights.value, 13_107_200, 2)?;
        for weight in weights.aux.iter().take(3) { self.weight(weight, 40960, 4)?; }
        self.weight(weights.aux[3], 81920, 2)?;
        let mut commands = Vec::new(); commands.try_reserve_exact(19).map_err(|_| Error::HostAllocation)?;
        self.qwen(&mut commands, Operation::Bf16, &[weights.key, self.buffer(0)?, self.buffer(3)?], qwen_ffi::bf16_layout(10240, 2560)?)?;
        self.scan(&mut commands, 0)?;
        self.qwen(&mut commands, Operation::Bf16, &[weights.value, self.buffer(0)?, self.buffer(4)?], qwen_ffi::bf16_layout(2560, 2560)?)?;
        self.scan(&mut commands, 1)?;
        self.qwen(&mut commands, Operation::PleNorm, &[self.buffer(3)?, weights.aux[0], self.buffer(5)?], Operation::PleNorm.layout())?;
        self.scan(&mut commands, 2)?;
        self.qwen(&mut commands, Operation::PleNorm, &[self.buffer(1)?, weights.aux[1], self.buffer(6)?], Operation::PleNorm.layout())?;
        self.scan(&mut commands, 3)?;
        self.qwen(&mut commands, Operation::PleGate, &[self.buffer(5)?, self.buffer(6)?, self.buffer(7)?], Operation::PleGate.layout())?;
        self.scan(&mut commands, 4)?;
        self.qwen(&mut commands, Operation::PleBroadcast, &[self.buffer(4)?, self.buffer(7)?, self.buffer(8)?], Operation::PleBroadcast.layout())?;
        self.scan(&mut commands, 5)?;
        self.qwen(&mut commands, Operation::PleNorm, &[self.buffer(8)?, weights.aux[2], self.buffer(9)?], Operation::PleNorm.layout())?;
        self.scan(&mut commands, 6)?;
        self.qwen(&mut commands, Operation::PleConv, &[self.buffer(2)?, self.buffer(9)?, weights.aux[3], self.buffer(10)?, self.buffer(11)?], Operation::PleConv.layout())?;
        self.scan(&mut commands, 7)?; self.scan(&mut commands, 8)?;
        self.qwen(&mut commands, Operation::PleResidual, &[self.buffer(1)?, self.buffer(8)?, self.buffer(10)?, self.buffer(12)?], Operation::PleResidual.layout())?;
        self.scan(&mut commands, 9)?;
        let mut embedding_bytes = float_staging(embedding)?;
        let mut streams_bytes = float_staging(streams)?;
        let mut history_bytes = float_staging(history)?;
        let mut statuses = staging(40)?;
        let mut streams_out = staging(40960)?;
        let mut history_out = staging(368640)?;
        let mut streams_values = float_owner(10240)?;
        let mut history_values = float_owner(92160)?;
        let mut reset = ffi::MmqResidentArguments::zero(handles[13], 10);
        let context = self.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_from(handles[0], &embedding_bytes);
        if operation.is_ok() { operation = context.driver.api.copy_from(handles[1], &streams_bytes); }
        if operation.is_ok() { operation = context.driver.api.copy_from(handles[2], &history_bytes); }
        if operation.is_ok() { operation = context.driver.api.launch_mmq_resident(self.finite.ok_or(Error::ContextPoisoned)?[0], 10, &mut reset); }
        for command in &mut commands {
            if operation.is_err() { break; }
            operation = command.launch(context);
        }
        if operation.is_ok() { operation = context.driver.api.copy_to(handles[13], &mut statuses); }
        if operation.is_ok() { operation = context.driver.api.copy_to(handles[12], &mut streams_out); }
        if operation.is_ok() { operation = context.driver.api.copy_to(handles[11], &mut history_out); }
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() { self.failed = true; context.poisoned.set(true); }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((commands, reset, embedding_bytes, streams_bytes, history_bytes,
                statuses, streams_out, history_out, streams_values, history_values, weights));
            context.retain_driver();
            return combine(combine(operation, sync), pop).map(|()| unreachable!("uncertain PLE drain"));
        }
        combine(combine(operation, sync), pop)?;
        let mut flags = [0; 10];
        for (flag, bytes) in flags.iter_mut().zip(statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 { self.failed = true; context.poisoned.set(true); return Err(Error::InvalidDriverValue("PLE finite status")); }
        }
        for (value, bytes) in streams_values.iter_mut().zip(streams_out.as_chunks::<4>().0) { *value = f32::from_le_bytes(*bytes); }
        for (value, bytes) in history_values.iter_mut().zip(history_out.as_chunks::<4>().0) { *value = f32::from_le_bytes(*bytes); }
        // Staging is no longer exposed or used once the actual completion drains.
        embedding_bytes.clear(); streams_bytes.clear(); history_bytes.clear();
        Ok(PleClosedCompletion { owner: self, flags, streams: streams_values.into_boxed_slice(), history: history_values.into_boxed_slice() })
    }
    pub fn close(mut self) -> Result<()> { self.close_inner() }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true; self.functions = None; self.finite = None;
        let mut result = Ok(());
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
                let release = if self.context.is_poisoned() { std::mem::forget(buffer); Err(Error::ContextPoisoned) } else { buffer.release() };
                if release.is_err() { self.context.poisoned.set(true); }
                result = combine(result, release);
            }
        }
        if let Some(module) = self.module.take() {
            let release = if self.context.is_poisoned() { self.context.retain_driver(); Err(Error::ContextPoisoned) }
            else { match self.context.enter() { Ok(guard) => {
                let unload = self.context.driver.api.unload(module); let pop = guard.finish(); combine(unload, pop)
            }, Err(error) => Err(error) } };
            if release.is_err() { self.context.poisoned.set(true); self.context.retain_driver(); }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for PleClosedQueue<'_> { fn drop(&mut self) { let _ = self.close_inner(); } }
fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new(); result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0); Ok(result)
}
fn float_staging(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = staging(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)?;
    for (value, out) in values.iter().zip(bytes.as_chunks_mut::<4>().0) { out.copy_from_slice(&value.to_le_bytes()); }
    Ok(bytes)
}
fn float_owner(count: usize) -> Result<Vec<f32>> {
    let mut result = Vec::new(); result.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
    result.resize(count, 0.0); Ok(result)
}
enum Command {
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
}
impl Command {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Qwen(function, operation, arguments) => context.driver.api.launch_qwen(*function, *operation, arguments),
            Self::Guard(function, grid, arguments) => context.driver.api.launch_mmq_resident(*function, *grid, arguments),
        }
    }
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "ple_closed_queue_gpu.rs"]
mod gpu;
