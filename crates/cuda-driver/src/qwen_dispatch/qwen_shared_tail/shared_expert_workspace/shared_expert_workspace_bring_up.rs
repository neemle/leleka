//! Bring-up of the shared-expert workspace: asset and budget checks, buffer allocation, kernel loading, accessors.
//! Also the admission of caller inputs: right size, same context, and no overlap with the workspace-owned buffers.

use super::{
    Context, DenseFormat, DeviceBuffer, Error, Kernels, OPERATIONS, Pair, ProjectionKind, ProjectionStyle, RESERVE,
    Result, SIZES, SharedExpertWeights, SharedExpertWorkspace, TOTAL, combine, ffi, qwen_ffi, registered,
};

impl<'ctx> SharedExpertWorkspace<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        check_new(context)?;
        let buffers = std::array::from_fn(|_| None);
        let mut owner = Self { context, buffers, module: None, kernels: None, generation: 0, failed: false };
        if let Err(error) = owner.init_resources() {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    /// Allocates every buffer, loads the kernels under the context guard and re-checks the free reserve.
    fn init_resources(&mut self) -> Result<()> {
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
        // Real module residency is implicit CUDA memory. Preserve the actual free reserve too.
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        self.handles()?;
        Ok(())
    }
    fn load_kernels(&mut self) -> Result<Kernels> {
        let context = self.context;
        let (gu, down) = projection_pairs(context)?;
        let mut qwen = [None; 4];
        for (i, operation) in OPERATIONS.into_iter().enumerate() {
            let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
            qwen[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
        }
        let module = context.driver.api.load_mmq_resident()?;
        self.module = Some(module);
        let finite = [
            context.driver.api.mmq_resident_function(module, 0)?,
            context.driver.api.mmq_resident_function(module, 1)?,
        ];
        Ok(Kernels { gu, down, qwen: qwen.map(|x| x.expect("four closed entries resolved")), guard: finite })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(in super::super) fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[i].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn handles(&self) -> Result<[ffi::BufferHandle; 11]> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 11];
        for i in 0..11 {
            handles[i] = self.checked_owner(i, &handles[..i])?;
        }
        Ok(handles)
    }
    /// Buffer `i` must belong to this context, have exactly its size and overlap no earlier buffer.
    fn checked_owner(&self, i: usize, earlier: &[ffi::BufferHandle]) -> Result<ffi::BufferHandle> {
        let buffer = self.buffer(i)?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != SIZES[i] {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(SIZES[i], 4)?;
        for (j, other) in earlier.iter().enumerate() {
            if handle.overlaps(SIZES[i], *other, SIZES[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }
    pub(in super::super) fn inputs(
        &self,
        activation: &DeviceBuffer<'_>,
        weights: &SharedExpertWeights<'_, '_>,
        packed: &DeviceBuffer<'_>,
        owned: [ffi::BufferHandle; 11],
    ) -> Result<[ffi::BufferHandle; 6]> {
        let buffers = [activation, weights.gate, weights.up, weights.down, weights.scalar, packed];
        let sizes = [
            10240,
            weights.gu_kind[0].weight_bytes(),
            weights.gu_kind[1].weight_bytes(),
            weights.down_kind.weight_bytes(),
            5120,
            102400,
        ];
        let mut handles = [owned[0]; 6];
        for (i, buffer) in buffers.into_iter().enumerate() {
            handles[i] = self.checked_input(buffer, sizes[i], (if i == 4 { 2 } else { 4 }, owned))?;
            // Immutable inputs may share an owner as in the original per-role APIs.
            // Every output/scratch/status/route owner must be disjoint from all inputs.
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    /// An input must belong to this context, have exactly `size` bytes and overlap no owned buffer.
    fn checked_input(
        &self,
        buffer: &DeviceBuffer<'_>,
        size: usize,
        (alignment, owned): (u64, [ffi::BufferHandle; 11]),
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != size {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(size, alignment)?;
        for (j, h) in owned.into_iter().enumerate() {
            if handle.overlaps(size, h, SIZES[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }
}

/// Context must be live, every operation asset valid, and the workspace plus reserve must fit the budget.
fn check_new(context: &Context<'_>) -> Result<()> {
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

fn common_pair(context: &Context<'_>, format: DenseFormat) -> Result<Pair> {
    let kind = ProjectionKind::Dense(format);
    let (quant, project) = context.common_kernels(kind)?;
    Ok(Pair { quant, project, style: ProjectionStyle::Common(kind) })
}

/// The gate/up projection pairs (Q4_K, Q5_K, Q6_K, IQ4_XS) and the down pairs (Q8_0, IQ4_NL).
fn projection_pairs(context: &Context<'_>) -> Result<([Pair; 4], [Pair; 2])> {
    let q4 = common_pair(context, DenseFormat::Q4_K)?;
    let q5 = context.q5_kernels()?;
    let q6 = context.q6_kernels()?;
    let xs = common_pair(context, DenseFormat::IQ4_XS)?;
    let gu = [
        q4,
        Pair { quant: q5.quantize, project: q5.project, style: ProjectionStyle::Q5 },
        Pair { quant: q6.quantize, project: q6.project, style: ProjectionStyle::Q6 },
        xs,
    ];
    Ok((gu, [common_pair(context, DenseFormat::Q8_0)?, common_pair(context, DenseFormat::IQ4_NL)?]))
}
