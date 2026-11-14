//! The MTP input workspace owner and its completion: Context constructor, admission, bring-up (kernels and nine
//! private owners), begin, close, and the completion that reports a numerical refusal or hands out the streams.

use super::{
    Context, DenseFormat, DeviceBuffer, Error, Kernels, MtpInputCompletion, MtpInputPrefix, MtpInputRefusal,
    MtpInputWorkspace, OPERATIONS, ProjectionKind, RESERVE, Result, SIZES, TOTAL, combine, ffi, qwen_ffi, registered,
    staging,
};

impl MtpInputCompletion<'_, '_> {
    pub fn numerical_refusal(&self) -> Option<MtpInputRefusal> {
        self.refusal.map(|r| r.0)
    }
    pub fn refusal_stage(&self) -> Option<&'static str> {
        self.refusal.map(|r| r.1)
    }
    pub fn into_streams(self) -> std::result::Result<Box<[f32]>, MtpInputRefusal> {
        if let Some((error, _)) = self.refusal {
            return Err(error);
        }
        debug_assert_eq!(self.workspace.generation, self.generation);
        debug_assert!(self.statuses.iter().all(|s| *s == 0));
        Ok(self.values)
    }
}
/// The registered function of each of the three Qwen operations, in `OPERATIONS` order.
fn qwen_functions(context: &Context<'_>) -> Result<[ffi::FunctionHandle; 3]> {
    let mut qwen = [None; 3];
    for (i, operation) in OPERATIONS.into_iter().enumerate() {
        let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
        qwen[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
    }
    Ok([
        qwen[0].ok_or(Error::ContextPoisoned)?,
        qwen[1].ok_or(Error::ContextPoisoned)?,
        qwen[2].ok_or(Error::ContextPoisoned)?,
    ])
}
/// Little-endian host staging of the embedding row and the four hidden streams.
fn stage_inputs(embedding: &[f32], streams: &[f32]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut e = staging(10240)?;
    let mut r = staging(40960)?;
    for (v, out) in embedding.iter().zip(e.as_chunks_mut::<4>().0) {
        out.copy_from_slice(&v.to_le_bytes());
    }
    for (v, out) in streams.iter().zip(r.as_chunks_mut::<4>().0) {
        out.copy_from_slice(&v.to_le_bytes());
    }
    Ok((e, r))
}
impl Context<'_> {
    pub fn mtp_input_workspace(&self) -> Result<MtpInputWorkspace<'_>> {
        MtpInputWorkspace::new(self)
    }
}
impl<'ctx> MtpInputWorkspace<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::admit(context)?;
        let mut owner = Self {
            context,
            buffers: std::array::from_fn(|_| None),
            module: None,
            kernels: None,
            generation: 0,
            failed: false,
        };
        if let Err(error) = owner.bring_up() {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    fn admit(context: &Context<'_>) -> Result<()> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for operation in OPERATIONS {
            qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?.validate(operation)?;
        }
        let required = TOTAL.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn bring_up(&mut self) -> Result<()> {
        let context = self.context;
        for (i, size) in SIZES.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(size)?);
        }
        let guard = context.enter()?;
        let load = self.load_kernels();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        self.kernels = Some(combine(load, pop)?);
        Ok(())
    }
    fn load_kernels(&mut self) -> Result<Kernels> {
        let context = self.context;
        let (quant, project) = context.common_kernels(ProjectionKind::Dense(DenseFormat::Q8_0))?;
        let qwen = qwen_functions(context)?;
        let module = context.driver.api.load_mmq_resident()?;
        self.module = Some(module);
        let finite = [
            context.driver.api.mmq_resident_function(module, 0)?,
            context.driver.api.mmq_resident_function(module, 1)?,
        ];
        Ok(Kernels { qwen, quant, project, guard: finite })
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[index].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handles(&self) -> Result<[ffi::BufferHandle; 9]> {
        if self.is_failed() || self.kernels.is_none() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 9];
        for i in 0..SIZES.len() {
            handles[i] = self.checked_handle(i, &handles[..i])?;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    /// The validated handle of owner `i`, disjoint from the handles of the owners before it.
    fn checked_handle(&self, i: usize, prior: &[ffi::BufferHandle]) -> Result<ffi::BufferHandle> {
        let size = SIZES[i];
        let b = self.buffer(i)?;
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != size {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(size, 4)?;
        for (j, earlier) in prior.iter().enumerate() {
            if h.overlaps(size, *earlier, SIZES[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    /// Owned host staging only. Acquire the first genuine weight at its original seam.
    pub fn begin<'lease>(&'lease mut self, embedding: &[f32], streams: &[f32]) -> Result<MtpInputPrefix<'lease, 'ctx>> {
        self.handles()?;
        if embedding.len() != 2560 || streams.len() != 10240 {
            return Err(Error::InvalidQwenShape);
        }
        if embedding.iter().chain(streams).any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("MTP input finite source"));
        }
        self.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let (e, r) = stage_inputs(embedding, streams)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(24).map_err(|_| Error::HostAllocation)?;
        let mut weights = Vec::new();
        weights.try_reserve_exact(7).map_err(|_| Error::HostAllocation)?;
        Ok(MtpInputPrefix {
            workspace: self,
            weights,
            commands,
            embedding: e,
            streams: r,
            phase: 0,
            checks: 0,
            refusal: None,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
