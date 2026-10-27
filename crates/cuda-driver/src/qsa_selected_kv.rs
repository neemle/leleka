//! Fixed lossless byte transport. Runtime, not this driver, authenticates page provenance.
use super::*;
use crate::qwen_ffi::{self, Operation};

const CELLS: usize = 2051;
const LAYERS: usize = 12;
const CELL: usize = 1024;
const PACKED: usize = CELLS * CELL;
const CACHE: usize = LAYERS * PACKED;
const MAP: usize = CELLS * 4;
const SIZES: [usize; 8] = [CACHE, CACHE, PACKED, PACKED, PACKED, PACKED, MAP, MAP];
const TOTAL: usize = 58_822_680;
const RESERVE: usize = 128 * 1024 * 1024;
const PTX: &[u8] = concat!(include_str!("qsa_selected_kv.ptx"), "\0").as_bytes();
// Root replaces these ONLY after real offline NVCC output is pinned in a new derivative.
const PTX_SHA: Option<[u8; 32]> = Some([
    79, 42, 210, 4, 16, 155, 221, 151, 74, 124, 150, 93, 8, 217, 6, 74, 245, 39, 86, 177, 246, 252,
    21, 2, 127, 71, 125, 226, 253, 136, 63, 146,
]);
const PTX_BYTES: Option<usize> = Some(3842);

pub(crate) fn asset() -> Result<&'static [u8]> {
    let digest = PTX_SHA.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = PTX_BYTES.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(PTX.len())
        || PTX.last() != Some(&0)
        || PTX[..bytes].contains(&0)
        || !PTX[..bytes].is_ascii()
        || qwen_ffi::sha256(&PTX[..bytes]) != digest
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(PTX)
}

/// Eight fixed allocations, exclusive current-generation products, no public raw carrier.
pub struct QsaSelectedKvWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 8],
    modules: [Option<ffi::ModuleHandle>; 2],
    functions: Option<[ffi::FunctionHandle; 3]>,
    initialized: Vec<bool>,
    generation: u64,
    failed: Cell<bool>,
}

pub struct QsaSelectedKvProducts<'lease, 'ctx> {
    workspace: &'lease mut QsaSelectedKvWorkspace<'ctx>,
    width: u32,
    generation: u64,
}

impl Context<'_> {
    pub fn qsa_selected_kv_workspace(&self) -> Result<QsaSelectedKvWorkspace<'_>> {
        QsaSelectedKvWorkspace::new(self)
    }
}

impl<'ctx> QsaSelectedKvWorkspace<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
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

    fn handles(&self) -> Result<[ffi::BufferHandle; 8]> {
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
    fn close_inner(&mut self) -> Result<()> {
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
impl Drop for QsaSelectedKvWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl QsaSelectedKvProducts<'_, '_> {
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn attend(&self, query: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>) -> Result<()> {
        let w = &*self.workspace;
        let h = w.handles()?;
        if self.generation != w.generation {
            return Err(Error::InvalidQwenShape);
        }
        let function = w.functions.ok_or(Error::ContextPoisoned)?[2];
        if !std::ptr::eq(w.context, query.context) || !std::ptr::eq(w.context, output.context) {
            return Err(Error::ContextMismatch);
        }
        if query.bytes != 24576 || output.bytes != 24576 {
            return Err(Error::InvalidQwenShape);
        }
        let q = query.handle.ok_or(Error::ContextPoisoned)?;
        let o = output.handle.ok_or(Error::ContextPoisoned)?;
        q.validate_projection_extent(24576, 4)?;
        o.validate_projection_extent(24576, 4)?;
        if q.overlaps(24576, o, 24576) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, handle) in h.iter().enumerate() {
            if q.overlaps(24576, *handle, SIZES[i]) || o.overlaps(24576, *handle, SIZES[i]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let bytes = self.width as usize * CELL;
        let k = h[2].checked_subspan(PACKED, 0, bytes)?;
        let v = h[3].checked_subspan(PACKED, 0, bytes)?;
        let layout = qwen_ffi::qsa_layout(Operation::QsaAttend, self.width)?;
        let mut handles = [q; 9];
        handles[..4].copy_from_slice(&[q, k, v, o]);
        let mut args = qwen_ffi::Arguments::with_layout(Operation::QsaAttend, layout, handles, 0.0);
        let guard = match w.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                w.failed.set(true);
                return Err(error);
            }
        };
        let launch = w
            .context
            .driver
            .api
            .launch_qwen(function, Operation::QsaAttend, &mut args);
        let sync = w.context.driver.api.synchronize();
        let pop = guard.finish();
        if launch.is_err() || sync.is_err() || pop.is_err() {
            w.failed.set(true);
        }
        if sync.is_err() || pop.is_err() {
            w.context.poisoned.set(true);
            std::mem::forget(args);
        }
        combine(combine(launch, sync), pop)
    }
}
fn owned_bytes(input: &[u8]) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(input.len())
        .map_err(|_| Error::HostAllocation)?;
    v.extend_from_slice(input);
    Ok(v)
}
fn slot_bytes(input: &[u32]) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(input.len() * 4)
        .map_err(|_| Error::HostAllocation)?;
    for n in input {
        v.extend_from_slice(&n.to_le_bytes());
    }
    Ok(v)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod selected_kv_installed {
    use super::*;
    struct RestoreHandle<'a, 'ctx> {
        buffer: &'a mut DeviceBuffer<'ctx>,
        previous: Option<ffi::BufferHandle>,
    }
    impl Drop for RestoreHandle<'_, '_> {
        fn drop(&mut self) {
            self.buffer.handle = self.previous;
        }
    }
    fn packed(order: &[usize], seed: usize) -> Vec<u8> {
        order
            .iter()
            .flat_map(|&cell| {
                (0..512).flat_map(move |i| {
                    let bits = match (i + cell + seed) % 5 {
                        0 => 0x8000u16,
                        1 => 0x0000,
                        2 => 0x3000,
                        3 => 0xb000,
                        _ => 0x3400,
                    };
                    bits.to_le_bytes()
                })
            })
            .collect()
    }
    fn upload<'ctx>(context: &'ctx Context<'ctx>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
        let mut buffer = context.allocate(bytes.len())?;
        if let Err(error) = buffer.copy_from(bytes) {
            return combine(Err(error), buffer.release());
        }
        Ok(buffer)
    }
    fn read(buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<Vec<u8>> {
        let mut output = vec![0; bytes];
        buffer.copy_to(&mut output)?;
        Ok(output)
    }
    #[test]
    #[ignore = "Root only; exact new asset, one lossless changed transport proof"]
    fn original_first_selected_kv_bytes_attention_reorder_refusals_cleanup() {
        if std::env::var("LELEKA_STRA172_RUN_QSA_SELECTED_KV").as_deref() != Ok("yes") {
            return;
        }
        let driver = Driver::load().expect("actual CUDA library");
        let device = driver.device(0).expect("actual device");
        let context = device
            .create_context(256 * 1024 * 1024)
            .expect("bounded actual context");
        let mut buffers = Vec::new();
        let mut workspace = None;
        let mut differences = 0usize;
        let mut compared = 0usize;
        let mut guards = 0usize;
        let operation: Result<()> = (|| {
            let query: Vec<u8> = (0..6144)
                .flat_map(|i| {
                    if i % 3 == 0 {
                        0.125f32.to_le_bytes()
                    } else {
                        (-0.125f32).to_le_bytes()
                    }
                })
                .collect();
            buffers.push(upload(&context, &query)?);
            buffers.push(context.allocate(24576)?);
            buffers.push(context.allocate(24576)?);
            let small = device.create_context(TOTAL + RESERVE - 1)?;
            let refused = small.qsa_selected_kv_workspace();
            if !matches!(refused, Err(Error::BudgetExceeded)) {
                return Err(Error::InvalidDriverValue("QSA budget guard"));
            }
            drop(refused);
            let small_allocated = small.allocated_bytes();
            small.close()?;
            if small_allocated != 0 {
                return Err(Error::InvalidDriverValue("QSA refused budget allocation"));
            }
            guards += 1;
            // Original attention FIRST, exact independently packed full-cell order.
            for (layer, misses, selected, seed) in [
                (0u32, vec![0u32, 17, 2050], vec![2050u32, 0, 17], 0usize),
                (0, vec![], vec![17, 2050, 0], 0),
                (0, vec![17], vec![17, 0, 2050], 1),
                (11, vec![0, 17, 2050], vec![0, 17, 2050], 2),
            ] {
                let ids: Vec<usize> = selected.iter().map(|n| *n as usize).collect();
                let mut keys = packed(&ids, 0);
                let mut values = packed(&ids, 0);
                for (j, &slot) in selected.iter().enumerate() {
                    let old_seed = if layer == 11 {
                        2
                    } else if slot == 17 && seed == 1 {
                        1
                    } else {
                        0
                    };
                    keys[j * CELL..(j + 1) * CELL]
                        .copy_from_slice(&packed(&[slot as usize], old_seed));
                    values[j * CELL..(j + 1) * CELL]
                        .copy_from_slice(&packed(&[slot as usize], old_seed + 7));
                }
                let key = upload(&context, &keys)?;
                let value = upload(&context, &values)?;
                let (query_owner, output_owner) = buffers.split_at_mut(1);
                let reference = context.qsa_attend(
                    &query_owner[0],
                    &key,
                    &value,
                    &mut output_owner[0],
                    selected.len() as u32,
                );
                let cleanup = combine(key.release(), value.release());
                combine(reference, cleanup)?;
                let expected = read(&buffers[1], 24576)?;
                if workspace.is_none() {
                    workspace = Some(context.qsa_selected_kv_workspace()?);
                }
                let owner = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
                let miss_ids: Vec<usize> = misses.iter().map(|n| *n as usize).collect();
                let (miss_k, miss_v) = (packed(&miss_ids, seed), packed(&miss_ids, seed + 7));
                let products = owner.prepare(layer, &misses, &miss_k, &miss_v, &selected)?;
                let h = products.workspace.handles()?;
                for (index, expected) in [(2, &keys), (3, &values)] {
                    let mut actual = vec![0; expected.len()];
                    let prefix = h[index].checked_subspan(PACKED, 0, actual.len())?;
                    let guard = context.enter()?;
                    let copy = context.driver.api.copy_to(prefix, &mut actual);
                    let sync = context.driver.api.synchronize();
                    let pop = guard.finish();
                    if sync.is_err() || pop.is_err() {
                        context.poisoned.set(true);
                        std::mem::forget(actual);
                        return combine(combine(copy, sync), pop);
                    }
                    combine(combine(copy, sync), pop)?;
                    differences += actual.iter().zip(expected).filter(|(a, b)| a != b).count();
                    compared += expected.len();
                }
                // Actual independent query/output owners, no forged product factory.
                let (left, right) = buffers.split_at_mut(2);
                products.attend(&left[0], &mut right[0])?;
                let prior_output = read(&right[0], 24576)?;
                let mut wrong = context.allocate(4)?;
                let refused = products.attend(&left[0], &mut wrong);
                let release = wrong.release();
                if !matches!(refused, Err(Error::InvalidQwenShape)) {
                    return Err(Error::InvalidDriverValue("QSA shape guard"));
                }
                release?;
                guards += 1;
                {
                    let previous = right[0].handle;
                    let alias = RestoreHandle {
                        buffer: &mut right[0],
                        previous,
                    };
                    alias.buffer.handle = left[0].handle;
                    if !matches!(
                        products.attend(&left[0], &mut *alias.buffer),
                        Err(Error::OutputAliasesInput)
                    ) {
                        return Err(Error::InvalidDriverValue("QSA alias guard"));
                    }
                    guards += 1;
                }
                let foreign = device.create_context(1024 * 1024)?;
                let foreign_query = upload(&foreign, &query)?;
                let refusal = products.attend(&foreign_query, &mut right[0]);
                let released = foreign_query.release();
                let allocated = foreign.allocated_bytes();
                let closed = foreign.close();
                if !matches!(refusal, Err(Error::ContextMismatch)) || allocated != 0 {
                    return Err(Error::InvalidDriverValue("QSA foreign guard"));
                }
                released?;
                closed?;
                guards += 1;
                let actual = read(&right[0], 24576)?;
                if actual != prior_output {
                    return Err(Error::InvalidDriverValue("QSA refused output mutation"));
                }
                if expected
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .chain(actual.as_chunks::<4>().0.iter())
                    .any(|b| !f32::from_le_bytes(*b).is_finite())
                {
                    return Err(Error::InvalidDriverValue("QSA full output finite"));
                }
                differences += actual
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(expected.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                compared += 6144;
                drop(products);
                let generation = owner.generation;
                let charged = context.allocated_bytes();
                for refused in [
                    owner.prepare(12, &[], &[], &[], &[0]).is_err(),
                    owner.prepare(layer, &[], &[], &[], &[0, 0]).is_err(),
                    owner
                        .prepare(layer, &[0, 0], &vec![0; 2048], &vec![0; 2048], &[0])
                        .is_err(),
                    owner.prepare(layer, &[], &[], &[], &[2051]).is_err(),
                    owner.prepare(layer, &[], &[], &[], &[18]).is_err(),
                    owner
                        .prepare(layer, &[0], &vec![0; 1023], &vec![0; 1023], &[0])
                        .is_err(),
                ] {
                    if !refused {
                        return Err(Error::InvalidDriverValue("QSA guard accepted"));
                    }
                    guards += 1;
                }
                let mut nonfinite = vec![0; 1024];
                nonfinite[510..512].copy_from_slice(&0x7e00u16.to_le_bytes());
                if owner
                    .prepare(layer, &[0], &nonfinite, &vec![0; 1024], &[0])
                    .is_ok()
                {
                    return Err(Error::InvalidDriverValue("QSA nonfinite accepted"));
                }
                guards += 1;
                if owner.generation != generation
                    || context.allocated_bytes() != charged
                    || owner.is_failed()
                {
                    return Err(Error::InvalidDriverValue("QSA prewrite mutation"));
                }
            }
            // Max-width phase runs AFTER all uninitialized-slot refusals above.
            // Original full-width attention FIRST with independent reverse order.
            let misses: Vec<u32> = (0..2051u32).collect();
            let selected: Vec<u32> = misses.iter().copied().rev().collect();
            let selected_ids: Vec<usize> = selected.iter().map(|n| *n as usize).collect();
            let missing_ids: Vec<usize> = misses.iter().map(|n| *n as usize).collect();
            // Each max-width cell has a unique finite first-halfword witness.
            let max_packed = |order: &[usize], seed: u16| -> Vec<u8> {
                order
                    .iter()
                    .flat_map(|&cell| {
                        (0..512).flat_map(move |lane| {
                            let bits = (0x2000u16 + cell as u16 + seed)
                                | if lane % 2 == 0 { 0 } else { 0x8000 };
                            bits.to_le_bytes()
                        })
                    })
                    .collect()
            };
            let keys = max_packed(&selected_ids, 3);
            let values = max_packed(&selected_ids, 10);
            let key = upload(&context, &keys)?;
            let value = upload(&context, &values)?;
            let (query_owner, output_owner) = buffers.split_at_mut(1);
            let reference =
                context.qsa_attend(&query_owner[0], &key, &value, &mut output_owner[0], 2051);
            let released = combine(key.release(), value.release());
            combine(reference, released)?;
            let expected_output = read(&buffers[1], 24576)?;
            let owner = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
            let generation = owner.generation;
            let products = owner.prepare(
                11,
                &misses,
                &max_packed(&missing_ids, 3),
                &max_packed(&missing_ids, 10),
                &selected,
            )?;
            if products.width() != 2051 || products.generation() != generation + 1 {
                return Err(Error::InvalidDriverValue("QSA max-width witness"));
            }
            let handles = products.workspace.handles()?;
            for (index, expected) in [(2, &keys), (3, &values)] {
                let mut actual = vec![0; expected.len()];
                let prefix = handles[index].checked_subspan(PACKED, 0, actual.len())?;
                let guard = context.enter()?;
                let copy = context.driver.api.copy_to(prefix, &mut actual);
                let sync = context.driver.api.synchronize();
                let pop = guard.finish();
                if sync.is_err() || pop.is_err() {
                    context.poisoned.set(true);
                    std::mem::forget(actual);
                    return combine(combine(copy, sync), pop);
                }
                combine(combine(copy, sync), pop)?;
                differences += actual.iter().zip(expected).filter(|(a, b)| a != b).count();
                compared += expected.len();
            }
            let (query_owner, output_owner) = buffers.split_at_mut(2);
            products.attend(&query_owner[0], &mut output_owner[0])?;
            let actual_output = read(&output_owner[0], 24576)?;
            if expected_output
                .as_chunks::<4>()
                .0
                .iter()
                .chain(actual_output.as_chunks::<4>().0.iter())
                .any(|b| !f32::from_le_bytes(*b).is_finite())
            {
                return Err(Error::InvalidDriverValue("QSA max-width finite output"));
            }
            differences += actual_output
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected_output.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            compared += 6144;
            drop(products);
            Ok(())
        })();
        let mut cleanup = workspace
            .take()
            .map_or(Ok(()), QsaSelectedKvWorkspace::close);
        drop(workspace);
        for buffer in buffers.drain(..) {
            cleanup = combine(cleanup, buffer.release());
        }
        drop(buffers);
        let sync = context.synchronize();
        let allocated = context.allocated_bytes();
        let closed = context.close();
        operation.expect("new transport operation");
        cleanup.expect("all owner cleanup");
        sync.expect("final sync");
        closed.expect("context close");
        assert_eq!(allocated, 0);
        assert_eq!(differences, 0);
        println!(
            "QSA_SELECTED_KV_COMPLETE compared_bytes_and_f32_words={compared} different=0 guards={guards} allocated=0"
        );
    }
}
