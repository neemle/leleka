//! Moved out of the parent module by STRA-338: impl GrMicrobatchRead.

#[allow(unused_imports)]
use super::*;


impl<'ctx> GrMicrobatchRead<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, tokens: usize, streams: &[f32]) -> Result<Self> {
        checked_row(tokens, 0, 40960)?;
        if streams.len() != tokens * 10240 {
            return Err(Error::InvalidQwenShape);
        }
        if streams.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro input finite"));
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = SIZES.iter().try_fold(RESERVE, |sum, n| {
            sum.checked_add(n * tokens).ok_or(Error::BudgetExceeded)
        })?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let staging = encode(streams)?;
        let mut owner = Self {
            context,
            tokens,
            buffers: std::array::from_fn(|_| None),
            finite_module: None,
            finite: None,
            phase: 0,
            failed: false,
        };
        let result = (|| {
            for (slot, size) in SIZES.into_iter().enumerate() {
                owner.buffers[slot] = Some(context.allocate(size * tokens)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                let module = context.driver.api.load_mmq_resident()?;
                owner.finite_module = Some(module);
                owner.finite = Some(context.driver.api.mmq_resident_function(module, 1)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver();
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            owner.buffers[0]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_owned(staging)?;
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(in super::super) fn buffer(&self, slot: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn handle(&self, slot: usize, row: usize) -> Result<ffi::BufferHandle> {
        let buffer = self.buffer(slot)?;
        let (whole, offset) = checked_row(self.tokens, row, SIZES[slot])?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.len() != whole {
            return Err(Error::InvalidQwenShape);
        }
        buffer
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(whole, offset, SIZES[slot])
    }
    pub(in super::super) fn validate(&self, weights: &[&DeviceBuffer<'_>]) -> Result<()> {
        if self.is_failed() || self.finite_module.is_none() || self.finite.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for (i, buffer) in self.buffers.iter().enumerate() {
            let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            self.handle(i, self.tokens - 1)?;
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            for prior in self.buffers[..i].iter().flatten() {
                if handle.overlaps(
                    buffer.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for weight in weights {
                if !std::ptr::eq(self.context, weight.context) {
                    return Err(Error::ContextMismatch);
                }
                if handle.overlaps(
                    buffer.bytes,
                    weight.handle.ok_or(Error::ContextPoisoned)?,
                    weight.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    pub(in super::super) fn row_arguments(
        &self,
        row: usize,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<[Arguments; 6]> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = [40960, 6553600, 6553600, 81920];
        let mut w = [self.handle(0, row)?; 4];
        for (i, weight) in weights.iter().enumerate() {
            if weight.len() != sizes[i] {
                return Err(Error::InvalidQwenShape);
            }
            w[i] = weight.handle.ok_or(Error::ContextPoisoned)?;
        }
        let mut h = [self.handle(0, row)?; 8];
        for (i, handle) in h.iter_mut().enumerate() {
            *handle = self.handle(i, row)?;
        }
        let sets: [&[ffi::BufferHandle]; 6] = [
            &[h[0], w[0], h[1]],
            &[w[1], h[1], h[2]],
            &[h[2], h[3]],
            &[w[2], h[3], h[4]],
            &[h[1], h[4], h[5], h[6]],
            &[w[3], h[1], h[7]],
        ];
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(6)
            .map_err(|_| Error::HostAllocation)?;
        for (operation, set) in OPS.into_iter().zip(sets) {
            let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
            asset.validate(operation)?;
            let layout = operation.layout();
            let mut handles = [set[0]; 9];
            handles[..set.len()].copy_from_slice(set);
            ranges_layout(operation, layout, handles, layout.bytes, false)?;
            prepared.push(Arguments::with_layout(operation, layout, handles, epsilon));
        }
        prepared.try_into().map_err(|_| Error::InvalidQwenShape)
    }
}
