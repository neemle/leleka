//! Moved out of the parent module by STRA-338: impl QsaSelectedKvWorkspace.

#[allow(unused_imports)]
use super::*;


impl<'ctx> QsaSelectedKvWorkspace<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        asset()?; // Pending asset refuses before allocation or module mutation.
        let attention =
            qwen_ffi::asset(Operation::QsaAttend).ok_or(Error::UnsupportedQwenOperation)?;
        attention.validate(Operation::QsaAttend)?;
        let required = TOTAL.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut initialized = Vec::new();
        initialized
            .try_reserve_exact(LAYERS * CELLS)
            .map_err(|_| Error::HostAllocation)?;
        initialized.resize(LAYERS * CELLS, false);
        let mut owner = Self {
            context,
            buffers: std::array::from_fn(|_| None),
            modules: [None; 2],
            functions: None,
            initialized,
            generation: 0,
            failed: Cell::new(false),
        };
        let operation = (|| {
            for (i, bytes) in SIZES.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(bytes)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                let transport = context.driver.api.load_qsa_selected()?;
                owner.modules[0] = Some(transport);
                let scatter = context.driver.api.qsa_selected_function(transport, false)?;
                let gather = context.driver.api.qsa_selected_function(transport, true)?;
                let original = context.driver.api.load_qwen_module(attention)?;
                owner.modules[1] = Some(original);
                let attend = context
                    .driver
                    .api
                    .qwen_function(original, Operation::QsaAttend)?;
                owner.functions = Some([scatter, gather, attend]);
                Ok(())
            })();
            combine(load, guard.finish())
        })();
        if let Err(error) = operation {
            return combine(Err(error), owner.close());
        }
        owner.handles()?;
        Ok(owner)
    }

    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed.get() || self.context.is_poisoned()
    }

    pub(super) fn handles(&self) -> Result<[ffi::BufferHandle; 8]> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let mut list = Vec::new();
        list.try_reserve_exact(8)
            .map_err(|_| Error::HostAllocation)?;
        for (i, buffer) in self.buffers.iter().enumerate() {
            let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            if !std::ptr::eq(self.context, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != SIZES[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(buffer.bytes, if i < 6 { 2 } else { 4 })?;
            for (j, prior) in list.iter().enumerate() {
                if handle.overlaps(buffer.bytes, *prior, SIZES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            list.push(handle);
        }
        list.try_into().map_err(|_| Error::InvalidQwenShape)
    }

    pub fn prepare<'lease>(
        &'lease mut self,
        layer: u32,
        miss_slots: &[u32],
        miss_k: &[u8],
        miss_v: &[u8],
        selected_slots: &[u32],
    ) -> Result<QsaSelectedKvProducts<'lease, 'ctx>> {
        let h = self.handles()?;
        let functions = self.functions.ok_or(Error::ContextPoisoned)?;
        if layer as usize >= LAYERS
            || !(1..=CELLS).contains(&selected_slots.len())
            || miss_slots.len() > CELLS
            || miss_k.len() != miss_slots.len() * CELL
            || miss_v.len() != miss_k.len()
        {
            return Err(Error::InvalidQwenShape);
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let mut missing = [false; CELLS];
        for &slot in miss_slots {
            if slot as usize >= CELLS || missing[slot as usize] {
                return Err(Error::InvalidQwenShape);
            }
            missing[slot as usize] = true;
        }
        let mut selected = [false; CELLS];
        for &slot in selected_slots {
            if slot as usize >= CELLS
                || selected[slot as usize]
                || (!missing[slot as usize]
                    && !self.initialized[layer as usize * CELLS + slot as usize])
            {
                return Err(Error::InvalidQwenShape);
            }
            selected[slot as usize] = true;
        }
        if miss_k
            .as_chunks::<2>()
            .0
            .iter()
            .chain(miss_v.as_chunks::<2>().0.iter())
            .any(|b| u16::from_le_bytes(*b) & 0x7c00 == 0x7c00)
        {
            return Err(Error::InvalidQwenShape);
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        // All fallible staging allocation and closed ranges precede the first copy.
        let stages = [
            owned_bytes(miss_k)?,
            owned_bytes(miss_v)?,
            slot_bytes(miss_slots)?,
            slot_bytes(selected_slots)?,
        ];
        let mut scatter = ffi::QsaSelectedArguments::new(
            [h[0], h[1], h[4], h[5], h[6]],
            layer,
            miss_slots.len() as u32,
        );
        let mut gather = ffi::QsaSelectedArguments::new(
            [h[0], h[1], h[2], h[3], h[7]],
            layer,
            selected_slots.len() as u32,
        );
        let misses = if miss_slots.is_empty() {
            None
        } else {
            Some([
                h[4].checked_subspan(PACKED, 0, stages[0].len())?,
                h[5].checked_subspan(PACKED, 0, stages[1].len())?,
                h[6].checked_subspan(MAP, 0, stages[2].len())?,
            ])
        };
        let selection = h[7].checked_subspan(MAP, 0, stages[3].len())?;
        let guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed.set(true);
                return Err(error);
            }
        };
        let mut operation = Ok(());
        if let Some(targets) = misses {
            for i in 0..3 {
                if operation.is_ok() {
                    operation = self.context.driver.api.copy_from(targets[i], &stages[i]);
                }
            }
            if operation.is_ok() {
                operation = self.context.driver.api.launch_qsa_selected(
                    functions[0],
                    miss_slots.len() as u32,
                    &mut scatter,
                );
            }
        }
        if operation.is_ok() {
            operation = self.context.driver.api.copy_from(selection, &stages[3]);
        }
        if operation.is_ok() {
            operation = self.context.driver.api.launch_qsa_selected(
                functions[1],
                selected_slots.len() as u32,
                &mut gather,
            );
        }
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed.set(true);
        }
        if sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget((stages, scatter, gather));
        }
        combine(combine(operation, sync), pop)?;
        for &slot in miss_slots {
            self.initialized[layer as usize * CELLS + slot as usize] = true;
        }
        self.generation = generation;
        Ok(QsaSelectedKvProducts {
            workspace: self,
            width: selected_slots.len() as u32,
            generation,
        })
    }

    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed.set(true);
        self.functions = None;
        let mut result = Ok(());
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, release);
            }
        }
        for slot in &mut self.modules {
            if let Some(module) = slot.take() {
                let release = if self.context.is_poisoned() {
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(guard) => {
                            combine(self.context.driver.api.unload(module), guard.finish())
                        }
                        Err(e) => Err(e),
                    }
                };
                if release.is_err() {
                    self.context.poisoned.set(true);
                    std::mem::forget(Rc::clone(&self.context.driver.api));
                }
                result = combine(result, release);
            }
        }
        result
    }
}
