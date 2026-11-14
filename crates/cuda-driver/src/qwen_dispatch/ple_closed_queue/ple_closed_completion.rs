//! Result of a completed closed PLE queue (numeric refusal or the final streams) and construction of the queue.
//! Construction validates the operator assets and checks the charge plus reserve against budget and free memory.

use super::{
    Admission, Arguments, CHARGE, Command, Context, DeviceBuffer, Error, OPS, OUTPUTS, Operation, PleClosedCompletion,
    PleClosedParts, PleClosedQueue, PleClosedRefusal, REFUSALS, RESERVE, Result, SIZES, admission, combine, ffi,
    qwen_ffi, registered,
};

impl PleClosedCompletion<'_, '_> {
    pub fn numerical_refusal(&self) -> Option<PleClosedRefusal> {
        self.flags.iter().zip(REFUSALS).find_map(|(flag, stage)| (*flag != 0).then_some(stage))
    }
    /// Only successful full-role finite completion exposes usable host state.
    pub fn into_parts(self) -> std::result::Result<PleClosedParts, PleClosedRefusal> {
        if let Some(error) = self.numerical_refusal() {
            return Err(error);
        }
        debug_assert!(!self.owner.is_failed());
        Ok((self.streams, self.history))
    }
}
/// The queue's charge plus the reserve must fit the context budget and the free device memory.
fn check_charge(context: &Context<'_>) -> Result<()> {
    let required = CHARGE.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
    if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
        || context.memory_info()?.0 < required
    {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
impl Context<'_> {
    pub fn ple_closed_queue(&self) -> Result<PleClosedQueue<'_>> {
        PleClosedQueue::new(self)
    }
}
impl<'ctx> PleClosedQueue<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for operation in OPS {
            qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?.validate(operation)?;
        }
        check_charge(context)?;
        let buffers = std::array::from_fn(|_| None);
        let mut owner = Self { context, buffers, module: None, functions: None, finite: None, failed: false };
        if let Err(error) = owner.init_resources() {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    /// Allocates every buffer, registers the operators and loads the finite kernels under the context guard.
    fn init_resources(&mut self) -> Result<()> {
        let context = self.context;
        for (i, bytes) in SIZES.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(bytes)?);
        }
        let guard = context.enter()?;
        let load = self.load_kernels();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        combine(load, pop)?;
        self.handles()?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_kernels(&mut self) -> Result<()> {
        let context = self.context;
        let mut functions = [None; 6];
        for (i, operation) in OPS.into_iter().enumerate() {
            let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
            functions[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
        }
        self.functions = Some(functions.map(|f| f.expect("six admitted original PLE operators")));
        let module = context.driver.api.load_mmq_resident()?;
        self.module = Some(module);
        self.finite = Some([
            context.driver.api.mmq_resident_function(module, 0)?,
            context.driver.api.mmq_resident_function(module, 1)?,
        ]);
        Ok(())
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        self.handles().map(|_| ())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[index].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handles(&self) -> Result<[ffi::BufferHandle; 14]> {
        if self.is_failed() || self.functions.is_none() || self.finite.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 14];
        for (i, bytes) in SIZES.into_iter().enumerate() {
            handles[i] = self.checked_buffer(i, bytes, &handles)?;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    /// Buffer `i` must belong to this context, have exactly `bytes` and overlap no earlier buffer.
    fn checked_buffer(&self, i: usize, bytes: usize, handles: &[ffi::BufferHandle; 14]) -> Result<ffi::BufferHandle> {
        let buffer = self.buffer(i)?;
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, 4)?;
        for (j, other) in handles.iter().take(i).enumerate() {
            if handle.overlaps(bytes, *other, SIZES[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }
    pub(super) fn weight(&self, weight: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<()> {
        if !std::ptr::eq(weight.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if weight.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = weight.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, alignment)?;
        for (owned, count) in self.handles()?.into_iter().zip(SIZES) {
            if handle.overlaps(bytes, owned, count) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    pub(super) fn qwen(
        &self,
        commands: &mut Vec<Command>,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        layout: qwen_ffi::Layout,
    ) -> Result<()> {
        let (_, layout, handles) = admission(
            self.context,
            buffers,
            Admission {
                operation,
                layout: Ok(layout),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        let index = OPS.iter().position(|op| *op == operation).ok_or(Error::UnsupportedQwenOperation)?;
        let function = self.functions.ok_or(Error::ContextPoisoned)?[index];
        commands.push(Command::Qwen(
            function,
            operation,
            Box::new(Arguments::with_layout(operation, layout, handles, 0.0)),
        ));
        Ok(())
    }
    pub(super) fn scan(&self, commands: &mut Vec<Command>, role: usize) -> Result<()> {
        let handles = self.handles()?;
        let output = OUTPUTS[role];
        let status = handles[13].checked_subspan(40, role * 4, 4)?;
        let words = u32::try_from(SIZES[output] / 4).map_err(|_| Error::InvalidQwenShape)?;
        commands.push(Command::Guard(
            self.finite.ok_or(Error::ContextPoisoned)?[1],
            words,
            ffi::MmqResidentArguments::finite(handles[output], status, 0, words, 0),
        ));
        Ok(())
    }
}
