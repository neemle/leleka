//! The QsaSelectedKvWorkspace owner: sealed asset admission, buffers and modules, validation of miss and selection
//! slots, the prepare step that scatters missed rows into cells and gathers the selection, and close.

use super::{
    CELL, CELLS, Cell, Context, DeviceBuffer, Error, LAYERS, MAP, Operation, PACKED, QsaKvMisses,
    QsaSelectedKvProducts, QsaSelectedKvWorkspace, RESERVE, Rc, Result, SIZES, TOTAL, asset, combine, ffi, owned_bytes,
    qwen_ffi, slot_bytes,
};

/// The staged host bytes, arguments and device targets of one `prepare` launch window.
struct SelectedLaunch {
    stages: [Vec<u8>; 4],
    scatter: ffi::QsaSelectedArguments,
    gather: ffi::QsaSelectedArguments,
    misses: Option<[ffi::BufferHandle; 3]>,
    selection: ffi::BufferHandle,
    miss_count: u32,
    selected_count: u32,
}
/// The shape of one layer's miss and selection lists.
fn check_shapes(
    layer: u32,
    (miss_slots, miss_k, miss_v): (&[u32], &[u8], &[u8]),
    selected_slots: &[u32],
) -> Result<()> {
    if layer as usize >= LAYERS
        || !(1..=CELLS).contains(&selected_slots.len())
        || miss_slots.len() > CELLS
        || miss_k.len() != miss_slots.len() * CELL
        || miss_v.len() != miss_k.len()
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
/// The missed rows must be finite FP16.
fn check_finite(miss_k: &[u8], miss_v: &[u8]) -> Result<()> {
    if miss_k
        .as_chunks::<2>()
        .0
        .iter()
        .chain(miss_v.as_chunks::<2>().0.iter())
        .any(|b| u16::from_le_bytes(*b) & 0x7c00 == 0x7c00)
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
/// A buffer is released; a poisoned context leaks it, and a failed release poisons the context.
fn release_buffer(context: &Context<'_>, buffer: DeviceBuffer<'_>) -> Result<()> {
    let release = if context.is_poisoned() {
        std::mem::forget(buffer);
        Err(Error::ContextPoisoned)
    } else {
        buffer.release()
    };
    if release.is_err() {
        context.poisoned.set(true);
    }
    release
}
/// A module is unloaded inside the context; a failure poisons the context and holds the driver for good.
fn unload_module(context: &Context<'_>, module: ffi::ModuleHandle) -> Result<()> {
    let release = if context.is_poisoned() {
        Err(Error::ContextPoisoned)
    } else {
        match context.enter() {
            Ok(guard) => combine(context.driver.api.unload(module), guard.finish()),
            Err(e) => Err(e),
        }
    };
    if release.is_err() {
        context.poisoned.set(true);
        std::mem::forget(Rc::clone(&context.driver.api));
    }
    release
}
impl<'ctx> QsaSelectedKvWorkspace<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let attention = Self::admit_new(context)?;
        let mut initialized = Vec::new();
        initialized.try_reserve_exact(LAYERS * CELLS).map_err(|_| Error::HostAllocation)?;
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
        if let Err(error) = owner.load(attention) {
            return combine(Err(error), owner.close());
        }
        owner.handles()?;
        Ok(owner)
    }
    /// The sealed attention asset, once the context and the device budget admit a workspace.
    fn admit_new(context: &Context<'_>) -> Result<&'static qwen_ffi::Asset> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        asset()?; // Pending asset refuses before allocation or module mutation.
        let attention = qwen_ffi::asset(Operation::QsaAttend).ok_or(Error::UnsupportedQwenOperation)?;
        attention.validate(Operation::QsaAttend)?;
        let required = TOTAL.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(attention)
    }
    fn load(&mut self, attention: &qwen_ffi::Asset) -> Result<()> {
        let context = self.context;
        for (i, bytes) in SIZES.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(bytes)?);
        }
        let guard = context.enter()?;
        let load = self.load_modules(attention);
        combine(load, guard.finish())
    }
    fn load_modules(&mut self, attention: &qwen_ffi::Asset) -> Result<()> {
        let context = self.context;
        let api = &context.driver.api;
        let transport = api.load_qsa_selected()?;
        self.modules[0] = Some(transport);
        let scatter = api.qsa_selected_function(transport, false)?;
        let gather = api.qsa_selected_function(transport, true)?;
        let original = api.load_qwen_module(attention)?;
        self.modules[1] = Some(original);
        let attend = api.qwen_function(original, Operation::QsaAttend)?;
        self.functions = Some([scatter, gather, attend]);
        Ok(())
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
        list.try_reserve_exact(8).map_err(|_| Error::HostAllocation)?;
        for (i, buffer) in self.buffers.iter().enumerate() {
            let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            let handle = self.buffer_handle(i, buffer, &list)?;
            list.push(handle);
        }
        list.try_into().map_err(|_| Error::InvalidQwenShape)
    }
    /// Buffer `i` belongs to this context, has its exact size and a valid extent, and overlaps none of the `prior`
    /// buffers' handles.
    fn buffer_handle(
        &self,
        i: usize,
        buffer: &DeviceBuffer<'_>,
        prior: &[ffi::BufferHandle],
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != SIZES[i] {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, if i < 6 { 2 } else { 4 })?;
        for (j, prior) in prior.iter().enumerate() {
            if handle.overlaps(buffer.bytes, *prior, SIZES[j]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }

    /// Scatters the `misses` into the cells of `layer` and gathers the `selected_slots` for the attention.
    pub fn prepare<'lease>(
        &'lease mut self,
        layer: u32,
        misses: QsaKvMisses<'_>,
        selected_slots: &[u32],
    ) -> Result<QsaSelectedKvProducts<'lease, 'ctx>> {
        let QsaKvMisses { slots: miss_slots, keys: miss_k, values: miss_v } = misses;
        let h = self.handles()?;
        let functions = self.functions.ok_or(Error::ContextPoisoned)?;
        let generation = self.check_request(layer, (miss_slots, miss_k, miss_v), selected_slots)?;
        let launch = Self::selected_launch(&h, layer, (miss_slots, miss_k, miss_v), selected_slots)?;
        self.run_selected(functions, launch)?;
        for &slot in miss_slots {
            self.initialized[layer as usize * CELLS + slot as usize] = true;
        }
        self.generation = generation;
        Ok(QsaSelectedKvProducts { workspace: self, width: selected_slots.len() as u32, generation })
    }
    /// The generation the request would publish, once its shape, slots, rows and the device budget are admitted.
    fn check_request(
        &self,
        layer: u32,
        (miss_slots, miss_k, miss_v): (&[u32], &[u8], &[u8]),
        selected_slots: &[u32],
    ) -> Result<u64> {
        check_shapes(layer, (miss_slots, miss_k, miss_v), selected_slots)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        self.check_slots(layer, miss_slots, selected_slots)?;
        check_finite(miss_k, miss_v)?;
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(generation)
    }
    /// Miss slots are unique and in range, selected slots are unique, in range and either missed now or already
    /// resident.
    fn check_slots(&self, layer: u32, miss_slots: &[u32], selected_slots: &[u32]) -> Result<()> {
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
                || (!missing[slot as usize] && !self.initialized[layer as usize * CELLS + slot as usize])
            {
                return Err(Error::InvalidQwenShape);
            }
            selected[slot as usize] = true;
        }
        Ok(())
    }
    /// All fallible staging allocation and closed ranges precede the first copy.
    fn selected_launch(
        h: &[ffi::BufferHandle; 8],
        layer: u32,
        (miss_slots, miss_k, miss_v): (&[u32], &[u8], &[u8]),
        selected_slots: &[u32],
    ) -> Result<SelectedLaunch> {
        let stages = [owned_bytes(miss_k)?, owned_bytes(miss_v)?, slot_bytes(miss_slots)?, slot_bytes(selected_slots)?];
        let (miss_count, selected_count) = (miss_slots.len() as u32, selected_slots.len() as u32);
        let scatter = ffi::QsaSelectedArguments::new([h[0], h[1], h[4], h[5], h[6]], layer, miss_count);
        let gather = ffi::QsaSelectedArguments::new([h[0], h[1], h[2], h[3], h[7]], layer, selected_count);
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
        Ok(SelectedLaunch { stages, scatter, gather, misses, selection, miss_count, selected_count })
    }
    /// Copy the staged rows in, scatter the misses and gather the selection inside the context, then drain.
    fn run_selected(&self, functions: [ffi::FunctionHandle; 3], mut launch: SelectedLaunch) -> Result<()> {
        let guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed.set(true);
                return Err(error);
            }
        };
        let operation = self.enqueue_selected(functions, &mut launch);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed.set(true);
        }
        if sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget(launch);
        }
        combine(combine(operation, sync), pop)
    }
    fn enqueue_selected(&self, functions: [ffi::FunctionHandle; 3], launch: &mut SelectedLaunch) -> Result<()> {
        let api = &self.context.driver.api;
        let mut operation = Ok(());
        if let Some(targets) = launch.misses {
            for (&target, stage) in targets.iter().zip(&launch.stages) {
                if operation.is_ok() {
                    operation = api.copy_from(target, stage);
                }
            }
            if operation.is_ok() {
                operation = api.launch_qsa_selected(functions[0], launch.miss_count, &mut launch.scatter);
            }
        }
        if operation.is_ok() {
            operation = api.copy_from(launch.selection, &launch.stages[3]);
        }
        if operation.is_ok() {
            operation = api.launch_qsa_selected(functions[1], launch.selected_count, &mut launch.gather);
        }
        operation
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
                result = combine(result, release_buffer(self.context, buffer));
            }
        }
        for slot in &mut self.modules {
            if let Some(module) = slot.take() {
                result = combine(result, unload_module(self.context, module));
            }
        }
        result
    }
}
