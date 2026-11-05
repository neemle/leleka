//! Moved out of the parent module by STRA-338: impl SharedExpertWorkspace.

#[allow(unused_imports)]
use super::*;


impl<'ctx> SharedExpertWorkspace<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for operation in OPERATIONS {
            qwen_ffi::asset(operation)
                .ok_or(Error::UnsupportedQwenOperation)?
                .validate(operation)?;
        }
        let required = TOTAL.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            buffers: std::array::from_fn(|_| None),
            module: None,
            kernels: None,
            generation: 0,
            failed: false,
        };
        let result = (|| {
            for (i, size) in SIZES.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(size)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                let common = |format| -> Result<Pair> {
                    let kind = ProjectionKind::Dense(format);
                    let (quant, project) = context.common_kernels(kind)?;
                    Ok(Pair {
                        quant,
                        project,
                        style: ProjectionStyle::Common(kind),
                    })
                };
                let q4 = common(DenseFormat::Q4_K)?;
                let q5 = context.q5_kernels()?;
                let q6 = context.q6_kernels()?;
                let xs = common(DenseFormat::IQ4_XS)?;
                let gu = [
                    q4,
                    Pair {
                        quant: q5.quantize,
                        project: q5.project,
                        style: ProjectionStyle::Q5,
                    },
                    Pair {
                        quant: q6.quantize,
                        project: q6.project,
                        style: ProjectionStyle::Q6,
                    },
                    xs,
                ];
                let down = [common(DenseFormat::Q8_0)?, common(DenseFormat::IQ4_NL)?];
                let mut qwen = [None; 4];
                for (i, operation) in OPERATIONS.into_iter().enumerate() {
                    let asset =
                        qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
                    qwen[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
                }
                let module = context.driver.api.load_mmq_resident()?;
                owner.module = Some(module);
                let finite = [
                    context.driver.api.mmq_resident_function(module, 0)?,
                    context.driver.api.mmq_resident_function(module, 1)?,
                ];
                Ok(Kernels {
                    gu,
                    down,
                    qwen: qwen.map(|x| x.expect("four closed entries resolved")),
                    guard: finite,
                })
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            owner.kernels = Some(combine(load, pop)?);
            // Real module residency is implicit CUDA memory. Preserve the actual free reserve too.
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            owner.handles()?;
            Ok(())
        })();
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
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
            let buffer = self.buffer(i)?;
            if !std::ptr::eq(self.context, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != SIZES[i] {
                return Err(Error::InvalidQwenShape);
            }
            handles[i] = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handles[i].validate_projection_extent(SIZES[i], 4)?;
            for j in 0..i {
                if handles[i].overlaps(SIZES[i], handles[j], SIZES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(handles)
    }
    pub(in super::super) fn inputs(
        &self,
        activation: &DeviceBuffer<'_>,
        weights: &SharedExpertWeights<'_, '_>,
        packed: &DeviceBuffer<'_>,
        owned: [ffi::BufferHandle; 11],
    ) -> Result<[ffi::BufferHandle; 6]> {
        let buffers = [
            activation,
            weights.gate,
            weights.up,
            weights.down,
            weights.scalar,
            packed,
        ];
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
            if !std::ptr::eq(self.context, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != sizes[i] {
                return Err(Error::InvalidQwenShape);
            }
            handles[i] = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handles[i].validate_projection_extent(sizes[i], if i == 4 { 2 } else { 4 })?;
            for (j, h) in owned.into_iter().enumerate() {
                if handles[i].overlaps(sizes[i], h, SIZES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            // Immutable inputs may share an owner as in the original per-role APIs.
            // Every output/scratch/status/route owner must be disjoint from all inputs.
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
}
