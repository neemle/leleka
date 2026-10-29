//! Closed GR admission and lifetime machinery. The backend is private and
//! cannot be implemented or selected by callers of the driver crate.
use crate::{
    Context, DeviceBuffer, Error, FixedKernel, Result, combine, ffi,
    qwen_ffi::{self, Arguments, Asset, OPERATIONS, Operation},
};
use std::{cell::Cell, rc::Rc};
#[path = "gr_batch_read.rs"]
pub(crate) mod gr_batch_read;

pub(super) struct Cache {
    slots: [Cell<Option<FixedKernel>>; OPERATIONS.len()],
}
impl Cache {
    pub(super) fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| Cell::new(None)),
        }
    }
}

trait Backend {
    fn poisoned(&self) -> bool;
    fn poison(&self);
    fn retain_driver(&self);
    fn push(&self) -> Result<()>;
    fn restore(&self) -> Result<()>;
    fn load(&self, asset: &Asset) -> Result<ffi::ModuleHandle>;
    fn resolve(
        &self,
        module: ffi::ModuleHandle,
        operation: Operation,
    ) -> Result<ffi::FunctionHandle>;
    fn unload(&self, module: ffi::ModuleHandle) -> Result<()>;
    fn launch(
        &self,
        kernel: ffi::FunctionHandle,
        operation: Operation,
        arguments: &mut Arguments,
    ) -> Result<()>;
    fn synchronize(&self) -> Result<()>;
}
impl Backend for Context<'_> {
    fn poisoned(&self) -> bool {
        self.poisoned.get() || self.handle.is_none()
    }
    fn poison(&self) {
        self.poisoned.set(true);
    }
    fn retain_driver(&self) {
        std::mem::forget(Rc::clone(&self.driver.api));
    }
    fn push(&self) -> Result<()> {
        self.driver
            .api
            .push(self.handle.ok_or(Error::ContextPoisoned)?)
    }
    fn restore(&self) -> Result<()> {
        self.driver.api.pop().and_then(|h| {
            if Some(h) == self.handle {
                Ok(())
            } else {
                Err(Error::UnexpectedContext)
            }
        })
    }
    fn load(&self, asset: &Asset) -> Result<ffi::ModuleHandle> {
        self.driver.api.load_qwen_module(asset)
    }
    fn resolve(
        &self,
        module: ffi::ModuleHandle,
        operation: Operation,
    ) -> Result<ffi::FunctionHandle> {
        self.driver.api.qwen_function(module, operation)
    }
    fn unload(&self, module: ffi::ModuleHandle) -> Result<()> {
        self.driver.api.unload(module)
    }
    fn launch(
        &self,
        kernel: ffi::FunctionHandle,
        operation: Operation,
        arguments: &mut Arguments,
    ) -> Result<()> {
        self.driver.api.launch_qwen(kernel, operation, arguments)
    }
    fn synchronize(&self) -> Result<()> {
        self.driver.api.synchronize()
    }
}

fn restore<B: Backend>(backend: &B) -> Result<()> {
    let result = backend.restore();
    if result.is_err() {
        backend.poison();
        backend.retain_driver();
    }
    result
}
fn registered<B: Backend>(backend: &B, cache: &Cache, asset: &Asset) -> Result<FixedKernel> {
    let slot = &cache.slots[asset.operation as usize];
    if let Some(kernel) = slot.get() {
        return Ok(kernel);
    }
    let module = backend.load(asset)?;
    match backend.resolve(module, asset.operation) {
        Ok(function) => {
            let kernel = FixedKernel { module, function };
            // Nothing is published until every required entry resolves. GR
            // v1 has exactly one entry per operation, independently cached.
            slot.set(Some(kernel));
            Ok(kernel)
        }
        Err(error) => {
            let cleanup = backend.unload(module);
            if cleanup.is_err() {
                backend.poison();
                backend.retain_driver();
            }
            combine(Err(error), cleanup)
        }
    }
}
fn execute<B: Backend>(
    backend: &B,
    cache: &Cache,
    asset: &Asset,
    mut arguments: Arguments,
) -> Result<()> {
    if backend.poisoned() {
        return Err(Error::ContextPoisoned);
    }
    asset.validate(asset.operation)?;
    if arguments.operation() != asset.operation {
        return Err(Error::InvalidQwenShape);
    }
    backend.push()?;
    let kernel = match registered(backend, cache, asset) {
        Ok(kernel) => kernel,
        Err(error) => return combine(Err(error), restore(backend)),
    };
    let launch = backend.launch(kernel.function, asset.operation, &mut arguments);
    // A failed launch can report earlier asynchronous work. Always sync every
    // attempted launch; preserve launch -> sync -> restoration precedence.
    let sync = backend.synchronize();
    if sync.is_err() {
        backend.poison();
        backend.retain_driver();
    }
    let pop = restore(backend);
    if sync.is_err() || pop.is_err() {
        std::mem::forget(arguments);
    }
    combine(combine(launch, sync), pop)
}

/// Initialize a closed pair without publishing either new slot or launching
/// work until both entries resolve and context restoration succeeds.
fn prepare_pair<B: Backend>(backend: &B, cache: &Cache, assets: [&Asset; 2]) -> Result<()> {
    if backend.poisoned() {
        return Err(Error::ContextPoisoned);
    }
    for asset in assets {
        asset.validate(asset.operation)?;
    }
    backend.push()?;
    let mut pending = [None; 2];
    let mut result = Ok(());
    for (i, asset) in assets.into_iter().enumerate() {
        if cache.slots[asset.operation as usize].get().is_some() {
            continue;
        }
        let module = match backend.load(asset) {
            Ok(module) => module,
            Err(error) => {
                result = Err(error);
                break;
            }
        };
        match backend.resolve(module, asset.operation) {
            Ok(function) => pending[i] = Some(FixedKernel { module, function }),
            Err(error) => {
                let cleanup = backend.unload(module);
                if cleanup.is_err() {
                    backend.poison();
                    backend.retain_driver();
                }
                result = combine(Err(error), cleanup);
                break;
            }
        }
    }
    if result.is_err() {
        for kernel in pending.into_iter().flatten() {
            if backend.poisoned() {
                backend.retain_driver();
                continue;
            }
            let cleanup = backend.unload(kernel.module);
            if cleanup.is_err() {
                backend.poison();
                backend.retain_driver();
            }
            result = combine(result, cleanup);
        }
        return combine(result, restore(backend));
    }
    restore(backend)?;
    for (asset, kernel) in assets.into_iter().zip(pending) {
        if let Some(kernel) = kernel {
            cache.slots[asset.operation as usize].set(Some(kernel));
        }
    }
    Ok(())
}
/// Resolve the fixed layer-read set privately. Existing independent slots are
/// retained; no newly loaded member is published until all six entries resolve
/// and the previous context is restored. There is no caller-selected operation.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
fn prepare_gr_read_set(context: &Context<'_>, assets: [&Asset; 5]) -> Result<[FixedKernel; 6]> {
    use crate::FixedOperation;
    let guard_slot = context.kernel_slot(FixedOperation::GrReadFinite);
    let mut kernels: [Option<FixedKernel>; 6] = std::array::from_fn(|i| {
        if i < 5 {
            context.qwen_kernels.slots[assets[i].operation as usize].get()
        } else {
            guard_slot.get()
        }
    });
    let mut pending = [None; 6];
    context.push()?;
    let mut operation = Ok(());
    for i in 0..6 {
        if kernels[i].is_some() {
            continue;
        }
        let module = if i < 5 {
            context.load(assets[i])
        } else {
            context
                .driver
                .api
                .load_fixed_module(FixedOperation::GrReadFinite)
        };
        let module = match module {
            Ok(module) => module,
            Err(error) => {
                operation = Err(error);
                break;
            }
        };
        let function = if i < 5 {
            context.resolve(module, assets[i].operation)
        } else {
            context
                .driver
                .api
                .fixed_function(module, FixedOperation::GrReadFinite)
        };
        // Retain every loaded module before any later fallible operation.
        match function {
            Ok(function) => {
                let kernel = FixedKernel { module, function };
                kernels[i] = Some(kernel);
                pending[i] = Some(kernel);
            }
            Err(error) => {
                let cleanup = context.unload(module);
                if cleanup.is_err() {
                    context.poison();
                    context.retain_driver();
                }
                operation = combine(Err(error), cleanup);
                break;
            }
        }
    }
    if operation.is_err() {
        for kernel in pending.into_iter().flatten() {
            if context.poisoned() {
                context.retain_driver();
                continue;
            }
            let cleanup = context.unload(kernel.module);
            if cleanup.is_err() {
                context.poison();
                context.retain_driver();
            }
            operation = combine(operation, cleanup);
        }
        return combine(operation, restore(context))
            .map(|()| unreachable!("failed closed registration remains primary"));
    }
    // If restoration is uncertain all uncommitted handles remain retained.
    restore(context)?;
    for i in 0..6 {
        if let Some(kernel) = pending[i] {
            if i < 5 {
                context.qwen_kernels.slots[assets[i].operation as usize].set(Some(kernel));
            } else {
                guard_slot.set(Some(kernel));
            }
        }
    }
    Ok(kernels.map(|kernel| kernel.expect("complete closed GR entry set")))
}

fn unload<B: Backend>(backend: &B, cache: &Cache) -> Result<()> {
    let mut result = Ok(());
    for operation in OPERATIONS {
        // Take before the only attempt; never retry a handle after an error.
        let Some(kernel) = cache.slots[operation as usize].take() else {
            continue;
        };
        if backend.poisoned() {
            backend.retain_driver();
            continue;
        }
        if let Err(error) = backend.push() {
            backend.poison();
            backend.retain_driver();
            result = combine(result, Err(error));
            continue;
        }
        let cleanup = backend.unload(kernel.module);
        if cleanup.is_err() {
            backend.poison();
            backend.retain_driver();
        }
        result = combine(result, combine(cleanup, restore(backend)));
    }
    result
}

#[cfg(test)]
fn ranges(
    operation: Operation,
    handles: [ffi::BufferHandle; 9],
    bytes: [usize; 9],
    in_place: bool,
) -> Result<()> {
    let layout = operation.layout();
    let mut full_handles = [handles[0]; 9];
    let mut full_bytes = [0; 9];
    full_handles.copy_from_slice(&handles);
    full_bytes.copy_from_slice(&bytes);
    ranges_layout(operation, layout, full_handles, full_bytes, in_place)
}
fn ranges_layout(
    operation: Operation,
    layout: qwen_ffi::Layout,
    handles: [ffi::BufferHandle; 9],
    bytes: [usize; 9],
    in_place: bool,
) -> Result<()> {
    // Fixed topology is already bounded. Still check the byte products,
    // native signed indices, launch geometry and device address endpoints.
    let elements = usize::try_from(layout.rows)
        .ok()
        .and_then(|m| m.checked_mul(layout.columns as usize))
        .ok_or(Error::InvalidQwenShape)?;
    if layout.count == 0
        || layout.count > 9
        || (operation != Operation::Bf16 && elements > i32::MAX as usize)
        || layout.grid == 0
        || layout.grid > i32::MAX as u32
        || layout.shared_bytes
            != if operation == Operation::QsaAttend {
                8332
            } else {
                0
            }
        || layout.grid_y == 0
        || layout.grid_y > i32::MAX as u32
        || layout.grid_z == 0
        || layout.grid_z > i32::MAX as u32
        || layout.block == 0
        || layout
            .block
            .checked_mul(layout.block_y)
            .is_none_or(|threads| threads == 0 || threads > 1024)
    {
        return Err(Error::InvalidQwenShape);
    }
    for i in 0..layout.count {
        if bytes[i] != layout.bytes[i] {
            return Err(Error::InvalidQwenShape);
        }
        // BF16 uses mul.wide.u32 row offset and u64 address arithmetic;
        // native pair counter is <=INT_MAX/2+256. Do not impose a false
        // signed-byte limit on that qualified 64-bit address expression.
        if operation != Operation::Bf16 {
            native_span(bytes[i])?;
        }
        handles[i]
            .validate_projection_extent(bytes[i], layout.align[i])
            .map_err(|_| Error::InvalidQwenShape)?;
    }
    if in_place && operation != Operation::InjectResidual {
        return Err(Error::OutputAliasesInput);
    }
    for i in 0..layout.count {
        for j in i + 1..layout.count {
            if !matches!(
                operation,
                Operation::KarPleScatter | Operation::KarPleDecode
            ) && layout.outputs & ((1 << i) | (1 << j)) == 0
            {
                continue;
            }
            if handles[i].overlaps(bytes[i], handles[j], bytes[j]) {
                if in_place && i == 0 && j == 3 && handles[0] == handles[3] && bytes[0] == bytes[3]
                {
                    continue;
                }
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}
fn native_span(bytes: usize) -> Result<()> {
    // Bound the greatest byte offset, not merely each dimension separately.
    // Current GR v1 arrays are smaller; future signed-address PTX cannot
    // silently inherit a weaker product-only admission rule.
    if bytes == 0 || bytes - 1 > i32::MAX as usize {
        Err(Error::InvalidQwenShape)
    } else {
        Ok(())
    }
}
struct Admission<'asset> {
    operation: Operation,
    layout: Result<qwen_ffi::Layout>,
    asset: Option<&'asset Asset>,
    epsilon: f32,
    in_place: bool,
}
fn admission<'asset>(
    context: &Context<'_>,
    buffers: &[&DeviceBuffer<'_>],
    request: Admission<'asset>,
) -> Result<(&'asset Asset, qwen_ffi::Layout, [ffi::BufferHandle; 9])> {
    if context.poisoned() {
        return Err(Error::ContextPoisoned);
    }
    for buffer in buffers {
        if !std::ptr::eq(context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
    }
    let asset = request.asset.ok_or(Error::UnsupportedQwenOperation)?;
    asset.validate(request.operation)?;
    let layout = request.layout?;
    if buffers.len() != layout.count
        || (request.operation.has_epsilon()
            && (!request.epsilon.is_finite() || request.epsilon < 0.0))
    {
        return Err(Error::InvalidQwenShape);
    }
    let first = buffers[0].handle.ok_or(Error::ContextPoisoned)?;
    let mut handles = [first; 9];
    let mut bytes = [0; 9];
    for (i, buffer) in buffers.iter().enumerate() {
        handles[i] = buffer.handle.ok_or(Error::ContextPoisoned)?;
        bytes[i] = buffer.bytes;
    }
    ranges_layout(request.operation, layout, handles, bytes, request.in_place)?;
    // v1 performs no device allocations: retained failed-free charges still
    // count, and any future scratch/status requires a new checked descriptor.
    if context.allocated.get() > context.budget {
        return Err(Error::BudgetExceeded);
    }
    Ok((asset, layout, handles))
}
fn owned_mtp_scratch<'a, 'd>(
    context: &'a Context<'d>,
    sizes: [usize; 4],
) -> Result<[DeviceBuffer<'a>; 4]> {
    let mut owners: [Option<DeviceBuffer<'a>>; 4] = std::array::from_fn(|_| None);
    for (i, size) in sizes.into_iter().enumerate() {
        match context.allocate(size) {
            Ok(buffer) => owners[i] = Some(buffer),
            Err(error) => {
                let mut result = Err(error);
                for buffer in owners.into_iter().flatten() {
                    result = combine(result, buffer.release());
                }
                return result.map(|()| unreachable!("allocation failure remains primary"));
            }
        }
    }
    Ok(owners.map(|buffer| buffer.expect("all four allocations succeeded")))
}

impl Context<'_> {
    /// Source-defined fixed 2560-value embedding RMS normalization. The
    /// producer validates finite semantic output after completed dispatch.
    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_attention_down(
        &self,
        r: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        down: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        lo: &mut DeviceBuffer<'_>,
        rs: &mut DeviceBuffer<'_>,
        injout: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrAttentionDown,
            &[r, norm, down, inject, lo, rs, injout],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_attention_up(
        &self,
        r: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        lo: &DeviceBuffer<'_>,
        rs: &DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrAttentionUp,
            &[r, norm, up, lo, rs, mixed],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_mlp_down(
        &self,
        r: &DeviceBuffer<'_>,
        bo: &DeviceBuffer<'_>,
        inj: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        down: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        lo: &mut DeviceBuffer<'_>,
        rs: &mut DeviceBuffer<'_>,
        injout: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrMlpDown,
            &[r, bo, inj, norm, down, inject, lo, rs, injout],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_mlp_up(
        &self,
        r: &DeviceBuffer<'_>,
        bo: &DeviceBuffer<'_>,
        inj: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        lo: &DeviceBuffer<'_>,
        rs: &DeviceBuffer<'_>,
        rout: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrMlpUp,
            &[r, bo, inj, norm, up, lo, rs, rout, mixed],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_quantize_scaled_2560(
        &self,
        input: &DeviceBuffer<'_>,
        q: &mut DeviceBuffer<'_>,
        scales: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpQuant2560, &[input, q, scales], 0.0, false)
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_quantize_scaled_640(
        &self,
        input: &DeviceBuffer<'_>,
        q: &mut DeviceBuffer<'_>,
        scales: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpQuant640, &[input, q, scales], 0.0, false)
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_s2_gate_up_tile(
        &self,
        codes: &DeviceBuffer<'_>,
        halfscales: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpS2GateUp,
            &[codes, halfscales, q, xscales, out],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_s2_down_tile(
        &self,
        codes: &DeviceBuffer<'_>,
        halfscales: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpS2Down,
            &[codes, halfscales, q, xscales, out],
            0.0,
            false,
        )
    }

    /// Original512-expert S2 bank; exactly640 gate then640 up results.
    /// No row/plane slices or caller geometry are exposed.
    pub fn mtp_s2_gate_up_full(
        &self,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2GateUpFull, bank, expert, q, xscales, out)
    }

    /// Original512-expert S2 bank; exactly2560 down results.
    pub fn mtp_s2_down_full(
        &self,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2DownFull, bank, expert, q, xscales, out)
    }

    #[allow(clippy::too_many_arguments)] // Two closed source ABIs, no caller geometry.
    fn mtp_s2_full_call(
        &self,
        operation: Operation,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let layout = qwen_ffi::mtp_s2_full_layout(operation, expert)?;
        let (asset, layout, handles) = admission(
            self,
            &[bank, q, xscales, out],
            Admission {
                operation,
                layout: Ok(layout),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, 0.0),
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_swiglu_640(
        &self,
        gateup: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpS2Swiglu, &[gateup, out], 0.0, false)
    }
    pub fn mtp_embedding_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpEmbeddingNorm,
            &[input, gamma, output],
            0.0,
            false,
        )
    }
    /// Normalize all four hidden streams together over exactly 10240 values.
    pub fn mtp_hidden_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpHiddenNorm,
            &[input, gamma, output],
            0.0,
            false,
        )
    }
    /// Add the normalized embedding independently to each hidden stream.
    pub fn mtp_broadcast_f32(
        &self,
        hidden: &DeviceBuffer<'_>,
        embedding: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpBroadcast,
            &[hidden, embedding, output],
            0.0,
            false,
        )
    }

    /// Closed causal dense MTP attention, FP16 cell-major K/V in ascending
    /// window order. Position determines width; scratch and launch dimensions
    /// are internal. Completion is distinct from producer finite publication.
    pub fn mtp_dense_attend_f16(
        &self,
        query: &DeviceBuffer<'_>,
        keys: &DeviceBuffer<'_>,
        values: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset =
            qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset =
            qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let inputs = [query, keys, values, &*output];
        let expected = [
            chunk_layout.bytes[0],
            chunk_layout.bytes[1],
            chunk_layout.bytes[2],
            merge_layout.bytes[3],
        ];
        for (i, buffer) in inputs.iter().enumerate() {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != expected[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle
                .validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })
                .map_err(|_| Error::InvalidQwenShape)?;
            for other in inputs.iter().take(i) {
                if handle.overlaps(
                    buffer.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let scratch = chunk_layout.bytes[3..6]
            .iter()
            .try_fold(256usize, |sum, size| sum.checked_add(*size))
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .allocated
            .get()
            .checked_add(scratch)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(
            self,
            [
                chunk_layout.bytes[3],
                chunk_layout.bytes[4],
                chunk_layout.bytes[5],
                256,
            ],
        )?;
        let result = (|| {
            let (chunk, cl, ch) = admission(
                self,
                &[query, keys, values, &acc, &max, &sum],
                Admission {
                    operation: Operation::MtpDenseChunk,
                    layout: Ok(chunk_layout),
                    asset: Some(chunk_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            let (merge, ml, mh) = admission(
                self,
                &[&acc, &max, &sum, output],
                Admission {
                    operation: Operation::MtpDenseMerge,
                    layout: Ok(merge_layout),
                    asset: Some(merge_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            prepare_pair(self, &self.qwen_kernels, [chunk, merge])
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        chunk,
                        Arguments::with_layout(Operation::MtpDenseChunk, cl, ch, 0.0),
                    )
                })
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        merge,
                        Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0),
                    )
                })
        })();
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }

    // Private transport-only adapter; original public attention remains exact.
    pub(super) fn mtp_dense_attend_ring_f16(
        &self,
        query: &DeviceBuffer<'_>,
        keys: &DeviceBuffer<'_>,
        values: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
        offset: usize,
    ) -> Result<()> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset =
            qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset =
            qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        // Full allocations are owned by the opaque ring. Only checked active
        // chronological spans enter the unchanged chunk/merge ABI.
        let inputs = [query, keys, values, &*output];
        let expected = [
            chunk_layout.bytes[0],
            super::mtp_dense_kv::HALF_RING_BYTES,
            super::mtp_dense_kv::HALF_RING_BYTES,
            merge_layout.bytes[3],
        ];
        let mut active = [query.handle.ok_or(Error::ContextPoisoned)?; 4];
        for (i, buffer) in inputs.iter().enumerate() {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != expected[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })?;
            for other in inputs.iter().take(i) {
                if handle.overlaps(
                    buffer.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            active[i] = if i == 1 || i == 2 {
                handle.checked_subspan(buffer.bytes, offset, chunk_layout.bytes[i])?
            } else {
                handle
            };
        }
        let scratch = chunk_layout.bytes[3..6]
            .iter()
            .try_fold(256usize, |sum, size| sum.checked_add(*size))
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .allocated
            .get()
            .checked_add(scratch)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(
            self,
            [
                chunk_layout.bytes[3],
                chunk_layout.bytes[4],
                chunk_layout.bytes[5],
                256,
            ],
        )?;
        let result = (|| {
            let chunk = chunk_asset;
            let cl = chunk_layout;
            let mut ch = [active[0]; 9];
            ch[..6].copy_from_slice(&[
                active[0],
                active[1],
                active[2],
                acc.handle.ok_or(Error::ContextPoisoned)?,
                max.handle.ok_or(Error::ContextPoisoned)?,
                sum.handle.ok_or(Error::ContextPoisoned)?,
            ]);
            ranges_layout(Operation::MtpDenseChunk, cl, ch, cl.bytes, false)?;
            let (merge, ml, mh) = admission(
                self,
                &[&acc, &max, &sum, output],
                Admission {
                    operation: Operation::MtpDenseMerge,
                    layout: Ok(merge_layout),
                    asset: Some(merge_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            prepare_pair(self, &self.qwen_kernels, [chunk, merge])
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        chunk,
                        Arguments::with_layout(Operation::MtpDenseChunk, cl, ch, 0.0),
                    )
                })
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        merge,
                        Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0),
                    )
                })
        })();
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }

    fn kar_ple_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        value: u32,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: qwen_ffi::kar_ple_layout(operation, value),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, 0.0),
        )
    }

    /// Fixed experimental PLE row-cache scatter. Missing qualification refuses
    /// before native mutation. Zero misses must skip this call.
    pub fn kar_ple_scatter(
        &self,
        cache: &mut DeviceBuffer<'_>,
        updates: &DeviceBuffer<'_>,
        count: u32,
    ) -> Result<()> {
        self.kar_ple_call(Operation::KarPleScatter, &[cache, updates], count)
    }

    /// Decode exactly sixteen fixed L2 PLE rows. Partition count is derived
    /// from the exact four-FP16 book extent; the producer validates row data.
    pub fn kar_ple_decode(
        &self,
        cache: &DeviceBuffer<'_>,
        slots: &DeviceBuffer<'_>,
        books: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        if !books.bytes.is_multiple_of(8) {
            return Err(Error::InvalidQwenShape);
        }
        let parts = u32::try_from(books.bytes / 8).map_err(|_| Error::InvalidQwenShape)?;
        self.kar_ple_call(
            Operation::KarPleDecode,
            &[cache, slots, books, output],
            parts,
        )
    }

    fn qsa_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        value: u32,
    ) -> Result<()> {
        // These four fixed kernels bake the identity RoPE (a private theta word, no scaling arguments); the
        // committed assets cannot rotate a scaled context, so a scaled serving context must never reach them.
        if matches!(
            operation,
            Operation::QsaRopeQ
                | Operation::QsaRopeK
                | Operation::QsaRopeIndexQ
                | Operation::QsaIndexAppend
        ) && crate::serving_context::serving_context().rope_is_scaled()
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: qwen_ffi::qsa_layout(operation, value),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, 0.0),
        )
    }

    /// Closed QSA split q gate; unqualified assets refuse before mutation.
    pub fn qsa_split_q_gate(
        &self,
        full: &DeviceBuffer<'_>,
        query: &mut DeviceBuffer<'_>,
        gate: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaSplit, &[full, query, gate], 0.0, false)
    }

    /// Closed QSA norm q; unqualified assets refuse before mutation.
    pub fn qsa_norm_q(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaNormQ, &[input, gamma, output], 0.0, false)
    }

    /// Closed QSA norm k; unqualified assets refuse before mutation.
    pub fn qsa_norm_k(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaNormK, &[input, gamma, output], 0.0, false)
    }

    /// Closed QSA norm index q; unqualified assets refuse before mutation.
    pub fn qsa_norm_index_q(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::QsaNormIndexQ,
            &[input, gamma, output],
            0.0,
            false,
        )
    }

    /// Closed QSA rope q; unqualified assets refuse before mutation.
    pub fn qsa_rope_q(
        &self,
        input: &DeviceBuffer<'_>,
        position: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaRopeQ, &[input, output], position)
    }

    /// Closed QSA rope k; unqualified assets refuse before mutation.
    pub fn qsa_rope_k(
        &self,
        input: &DeviceBuffer<'_>,
        position: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaRopeK, &[input, output], position)
    }

    /// Closed QSA rope index q; unqualified assets refuse before mutation.
    pub fn qsa_rope_index_q(
        &self,
        input: &DeviceBuffer<'_>,
        position: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaRopeIndexQ, &[input, output], position)
    }

    /// Closed QSA index append; unqualified assets refuse before mutation.
    pub fn qsa_index_append(
        &self,
        raw: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        prior: &DeviceBuffer<'_>,
        next: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        self.qsa_call(
            Operation::QsaIndexAppend,
            &[raw, gamma, prior, next],
            position,
        )
    }

    /// Closed QSA pack kv; unqualified assets refuse before mutation.
    pub fn qsa_pack_kv(
        &self,
        key: &DeviceBuffer<'_>,
        value: &DeviceBuffer<'_>,
        packed_key: &mut DeviceBuffer<'_>,
        packed_value: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::QsaPackKv,
            &[key, value, packed_key, packed_value],
            0.0,
            false,
        )
    }

    /// Closed QSA block scores; unqualified assets refuse before mutation.
    pub fn qsa_block_scores(
        &self,
        pooled: &DeviceBuffer<'_>,
        dead: &DeviceBuffer<'_>,
        index_query: &DeviceBuffer<'_>,
        scores: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        self.qsa_call(
            Operation::QsaBlockScores,
            &[pooled, dead, index_query, scores],
            position,
        )
    }

    /// Score only the exact initialized prefix of a bounded pooled-key owner.
    /// The original operation admission still checks shapes, context, aliases,
    /// qualification and budget. The scoped view never owns or frees memory.
    pub fn qsa_block_scores_prefix(
        &self,
        pooled: &DeviceBuffer<'_>,
        dead: &DeviceBuffer<'_>,
        index_query: &DeviceBuffer<'_>,
        scores: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let layout = qwen_ffi::qsa_layout(Operation::QsaBlockScores, position)?;
        let bytes = layout.bytes[0];
        if bytes == 0 || bytes > pooled.bytes {
            return Err(Error::InvalidQwenShape);
        }
        let view = std::mem::ManuallyDrop::new(DeviceBuffer {
            context: pooled.context,
            handle: pooled.handle,
            bytes,
            _thread: std::marker::PhantomData,
            borrowed: false,
        });
        self.qsa_block_scores(&view, dead, index_query, scores, position)
    }

    /// Closed QSA block topk; unqualified assets refuse before mutation.
    pub fn qsa_block_topk(
        &self,
        scores: &DeviceBuffer<'_>,
        ids: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaBlockTopk, &[scores, ids], position)
    }

    /// Closed QSA attend; unqualified assets refuse before mutation.
    pub fn qsa_attend(
        &self,
        query: &DeviceBuffer<'_>,
        packed_key: &DeviceBuffer<'_>,
        packed_value: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        width: u32,
    ) -> Result<()> {
        self.qsa_call(
            Operation::QsaAttend,
            &[query, packed_key, packed_value, output],
            width,
        )
    }

    /// Closed QSA gate f32; unqualified assets refuse before mutation.
    pub fn qsa_gate_f32(
        &self,
        attention: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaGate, &[attention, gate, output], 0.0, false)
    }

    /// Native quantized-expert SwiGLU on two fixed 640-value F32 vectors.
    pub fn moe_swiglu_f32(
        &self,
        gate: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MoeSwiglu, &[gate, up, output], 0.0, false)
    }

    /// Original BF16-rounded activation and DOUBLE shared scalar reduction.
    pub fn moe_shared_scalar_f32_bf16(
        &self,
        input: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MoeSharedScalar,
            &[input, weights, output],
            0.0,
            false,
        )
    }

    /// Scale one shared 2560-value vector by its completed scalar gate.
    pub fn moe_shared_scale_f32(
        &self,
        input: &DeviceBuffer<'_>,
        scalar: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MoeSharedScale,
            &[input, scalar, output],
            0.0,
            false,
        )
    }

    /// Original ordered DOUBLE reduction of ten routed outputs plus shared.
    /// All buffers store F32; only the fixed kernel's accumulator is F64.
    pub fn moe_combine_f64(
        &self,
        parts: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        shared: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MoeCombine,
            &[parts, weights, shared, output],
            0.0,
            false,
        )
    }

    /// Fixed PLE value projection: BF16-rounded activation, source double sum.
    pub fn ple_value_bf16_f32(
        &self,
        embedding: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleValue,
            &[embedding, weights, output],
            0.0,
            false,
        )
    }

    /// Complete fixed PLE Value projection; forty CTAs preserve each serial row sum.
    pub fn ple_value_full_bf16_f32(
        &self,
        embedding: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleValueFull,
            &[embedding, weights, output],
            0.0,
            false,
        )
    }

    /// Four PLE streams with the source's ordinary CUDA normalization profile.
    pub fn ple_grouped_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleNorm, &[input, gamma, output], 0.0, false)
    }

    pub fn ple_signed_gate_f32(
        &self,
        key: &DeviceBuffer<'_>,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleGate, &[key, query, output], 0.0, false)
    }

    pub fn ple_broadcast_f32(
        &self,
        value: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleBroadcast, &[value, gate, output], 0.0, false)
    }

    /// Nine row-fastest history entries per channel; candidate outputs disjoint.
    pub fn ple_conv_history_f32(
        &self,
        prior: &DeviceBuffer<'_>,
        normalized: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        next: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleConv,
            &[prior, normalized, weights, output, next],
            0.0,
            false,
        )
    }

    pub fn ple_residual_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        gated: &DeviceBuffer<'_>,
        convolution: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleResidual,
            &[residual, gated, convolution, output],
            0.0,
            false,
        )
    }

    /// Fixed decomposed GDN convolution over10240 channels and three prior taps.
    pub fn gdn_conv_silu_f32(
        &self,
        history: &DeviceBuffer<'_>,
        input: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        next_history: &mut DeviceBuffer<'_>,
        raw: &mut DeviceBuffer<'_>,
        h: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::GdnConv,
            &[history, input, weights, next_history, raw, h],
            0.0,
            false,
        )
    }
    /// Normalizes32 Q/K rows. Only the first4096 F32 values are written.
    pub fn gdn_qk_l2_f32(
        &self,
        h: &DeviceBuffer<'_>,
        normalized: &mut DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnQk, &[h, normalized], epsilon, false)
    }
    pub fn gdn_beta_sigmoid_f32(
        &self,
        beta: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnBeta, &[beta, output], 0.0, false)
    }
    pub fn gdn_gate_softplus_f32(
        &self,
        alpha: &DeviceBuffer<'_>,
        dt: &DeviceBuffer<'_>,
        a: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnGate, &[alpha, dt, a, output], 0.0, false)
    }
    /// Fixed state[(row*48+head)*128+column]; outputs are disjoint candidates.
    #[allow(clippy::too_many_arguments)] // Eight distinct source-defined pointer operands.
    pub fn gdn_step_f32(
        &self,
        state: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        k: &DeviceBuffer<'_>,
        v: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        beta: &DeviceBuffer<'_>,
        next_state: &mut DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::GdnStep,
            &[state, q, k, v, gate, beta, next_state, output],
            0.0,
            false,
        )
    }
    /// The unchanged recurrence consumes fixed Q/K/V ranges of completed
    /// producer allocations. No general buffer view or range is exposed.
    #[allow(clippy::too_many_arguments)] // Seven fixed source-defined owners.
    pub fn gdn_step_from_products_f32(
        &self,
        state: &DeviceBuffer<'_>,
        qk: &DeviceBuffer<'_>,
        h: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        beta: &DeviceBuffer<'_>,
        next_state: &mut DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let original = Operation::GdnStep.layout();
        // Admit the WHOLE real allocations, including aliases outside the
        // consumed ranges, before deriving any private pointer operands.
        let mut whole = original;
        whole.bytes = [3145728, 40960, 40960, 192, 192, 3145728, 24576, 0, 0];
        whole.align = [4; 9];
        whole.count = 7;
        whole.outputs = 0b1100000;
        let (asset, _, owners) = admission(
            self,
            &[state, qk, h, gate, beta, next_state, output],
            Admission {
                operation: Operation::GdnStep,
                layout: Ok(whole),
                asset: qwen_ffi::asset(Operation::GdnStep),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        let q = owners[1].checked_subspan(40960, 0, 8192)?;
        let k = owners[1].checked_subspan(40960, 8192, 8192)?;
        let v = owners[2].checked_subspan(40960, 16384, 24576)?;
        let handles = [
            owners[0], q, k, v, owners[3], owners[4], owners[5], owners[6], owners[0],
        ];
        ranges_layout(Operation::GdnStep, original, handles, original.bytes, false)?;
        // Same asset, eight-operand ABI, geometry and completed execution as
        // the original separate-input method. Runtime retains full finite
        // producer checks and authenticated row ownership before this call.
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(Operation::GdnStep, original, handles, 0.0),
        )
    }
    pub fn gdn_out_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        z: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<()> {
        self.qwen_call(
            Operation::GdnOutNorm,
            &[input, z, gamma, output],
            epsilon,
            false,
        )
    }
    /// One fixed512-expert/top10 router. Exact whole buffers are logits2048B,
    /// IDs40B and weights40B; each is aligned4 and owned by this Context.
    /// The typed producer validates finite logits before upload and validates
    /// IDs/weights after readback. Driver success attests completion only.
    pub fn qwen_route_top10(
        &self,
        logits: &DeviceBuffer<'_>,
        ids: &mut DeviceBuffer<'_>,
        weights: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::RouteTop10, &[logits, ids, weights], 0.0, false)
    }
    /// BF16 weights × unchanged F32 vector, using the native adaptive MMVF
    /// schedule. All raw weight/activation bit patterns remain admissible.
    /// The output is publishable only after a successful completed return.
    pub fn bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        shape: crate::Bf16ProjectionShape,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            &[weights, activation, output],
            Admission {
                operation: Operation::Bf16,
                layout: qwen_ffi::bf16_layout(shape.rows, shape.columns),
                asset: qwen_ffi::asset(Operation::Bf16),
                epsilon: 0.0,
                in_place: false,
            },
        )
        .map_err(|error| {
            if error == Error::InvalidQwenShape {
                Error::InvalidBf16ProjectionShape
            } else {
                error
            }
        })?;
        let arguments = Arguments::with_layout(Operation::Bf16, layout, handles, 0.0);
        execute(self, &self.qwen_kernels, asset, arguments)
    }
    fn qwen_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        epsilon: f32,
        in_place: bool,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon,
                in_place,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, epsilon),
        )
    }
    pub(super) fn unload_qwen_kernels(&self) -> Result<()> {
        unload(self, &self.qwen_kernels)
    }

    /// Complete one fixed layer GR read using the original five kernels and
    /// original finite mask. Bit i denotes nonfinite values at stage i; the
    /// caller uses the first set bit before publishing a stage result. This
    /// opt-in composite has one final completion fence, never a pending result
    /// or generic asynchronous capability. The old per-launch methods remain.
    #[allow(clippy::too_many_arguments)] // Exact closed five-operation operand set.
    pub fn gr_read_chain_queued(
        &self,
        residual: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        down_weights: &DeviceBuffer<'_>,
        up_weights: &DeviceBuffer<'_>,
        epsilon: f32,
        xn: &mut DeviceBuffer<'_>,
        down: &mut DeviceBuffer<'_>,
        activated: &mut DeviceBuffer<'_>,
        gates: &mut DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<u32> {
        let inputs = [residual, gamma, down_weights, up_weights];
        let outputs = [&*xn, &*down, &*activated, &*gates, &*products, &*mixed];
        // Original per-operation layout, asset, Context and native index
        // checks, all completed before any registration/allocation/mutation.
        let admitted = [
            admission(
                self,
                &[residual, gamma, &*xn],
                Admission {
                    operation: Operation::Norm,
                    layout: Ok(Operation::Norm.layout()),
                    asset: qwen_ffi::asset(Operation::Norm),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[down_weights, &*xn, &*down],
                Admission {
                    operation: Operation::Down,
                    layout: Ok(Operation::Down.layout()),
                    asset: qwen_ffi::asset(Operation::Down),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[&*down, &*activated],
                Admission {
                    operation: Operation::DownSilu,
                    layout: Ok(Operation::DownSilu.layout()),
                    asset: qwen_ffi::asset(Operation::DownSilu),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[up_weights, &*activated, &*gates],
                Admission {
                    operation: Operation::Up,
                    layout: Ok(Operation::Up.layout()),
                    asset: qwen_ffi::asset(Operation::Up),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[&*xn, &*gates, &*products, &*mixed],
                Admission {
                    operation: Operation::LayerGate,
                    layout: Ok(Operation::LayerGate.layout()),
                    asset: qwen_ffi::asset(Operation::LayerGate),
                    epsilon,
                    in_place: false,
                },
            )?,
        ];
        // Per-stage alias checks alone cannot see future weights or another
        // stage output. Refuse every cross-stage alias before the first write.
        for (i, output) in outputs.iter().enumerate() {
            let handle = output.handle.ok_or(Error::ContextPoisoned)?;
            for input in inputs {
                if handle.overlaps(
                    output.bytes,
                    input.handle.ok_or(Error::ContextPoisoned)?,
                    input.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for prior in &outputs[..i] {
                if handle.overlaps(
                    output.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self
            .allocated
            .get()
            .checked_add(4)
            .ok_or(Error::InvalidQwenShape)?
            > self.budget
        {
            return Err(Error::BudgetExceeded);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver")))]
        {
            return Err(Error::UnsupportedPlatform);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
        {
            let assets = std::array::from_fn(|i| admitted[i].0);
            let kernels = prepare_gr_read_set(self, assets)?;
            let status = self.allocate(4)?;
            let result = (|| {
                let status_handle = status.handle.ok_or(Error::ContextPoisoned)?;
                let mut arguments: [Arguments; 5] = std::array::from_fn(|i| {
                    let (asset, layout, handles) = admitted[i];
                    Arguments::with_layout(asset.operation, layout, handles, epsilon)
                });
                let handles = [
                    xn.handle.ok_or(Error::ContextPoisoned)?,
                    down.handle.ok_or(Error::ContextPoisoned)?,
                    activated.handle.ok_or(Error::ContextPoisoned)?,
                    gates.handle.ok_or(Error::ContextPoisoned)?,
                    products.handle.ok_or(Error::ContextPoisoned)?,
                    status_handle,
                ];
                let mut finite_arguments = ffi::GrReadGuardArguments::new(handles);
                // Owned host buffers outlive all attempted commands; never
                // pass stack/borrowed readback storage to an uncertain driver.
                let zero = vec![0u8; 4];
                let mut readback = vec![0u8; 4];
                let guard = self.enter()?;
                let mut commands = self.driver.api.copy_from(status_handle, &zero);
                for (i, argument) in arguments.iter_mut().enumerate() {
                    if commands.is_err() {
                        break;
                    }
                    commands = self.driver.api.launch_qwen(
                        kernels[i].function,
                        assets[i].operation,
                        argument,
                    );
                }
                if commands.is_ok() {
                    commands = self
                        .driver
                        .api
                        .launch_gr_read_guard(kernels[5].function, &mut finite_arguments);
                }
                if commands.is_ok() {
                    commands = self.driver.api.copy_to(status_handle, &mut readback);
                }
                // Fence ALL attempted same-stream commands even on a failed
                // enqueue. Launch/copy -> sync -> restore retains precedence.
                let sync = self.driver.api.synchronize();
                if sync.is_err() {
                    self.poison();
                    self.retain_driver();
                }
                let pop = guard.finish();
                if sync.is_err() || pop.is_err() {
                    std::mem::forget((arguments, finite_arguments, zero, readback));
                    return combine(combine(commands, sync), pop).map(|()| 0);
                }
                combine(combine(commands, sync), pop)?;
                let mask = u32::from_le_bytes(
                    readback
                        .as_slice()
                        .try_into()
                        .map_err(|_| Error::InvalidQwenShape)?,
                );
                if mask & !31 != 0 {
                    return Err(Error::InvalidDriverValue("GR finite witness"));
                }
                Ok(mask)
            })();
            combine(result, status.release())
        }
    }

    /// BF16[320,10240] weights × unchanged F32[10240] -> F32[320].
    /// The fixed asset must have a separate numerical qualification receipt.
    pub fn gr_down_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Down, &[weights, activation, output], 0.0, false)
    }
    /// BF16[10240,320] weights × unchanged F32[320] -> F32[10240].
    pub fn gr_up_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Up, &[weights, activation, output], 0.0, false)
    }
    /// BF16[4,10240] weights × unchanged F32[10240] -> F32[4].
    pub fn gr_inject_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectProjection,
            &[weights, activation, output],
            0.0,
            false,
        )
    }
    /// Weighted RMS over four streams of2560 F32 elements. Epsilon is finite
    /// and nonnegative (including -0.0), matching the native launch refusal.
    /// Outputs publish only after completion and restoration.
    pub fn gr_norm_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Norm, &[residual, gamma, output], epsilon, false)
    }
    /// Fixed source-ordered division byHC=4 followed by SiLU on320 F32 values.
    pub fn gr_down_silu_hc_f32(
        &self,
        down: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::DownSilu, &[down, output], 0.0, false)
    }
    /// Layer GR: separate products and ascending stream fused accumulation.
    /// xn/gates/products are F32[4,2560], mixed is F32[2560].
    pub fn gr_gate_mean_layer_fused_f32(
        &self,
        xn: &DeviceBuffer<'_>,
        gates: &DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::LayerGate,
            &[xn, gates, products, mixed],
            0.0,
            false,
        )
    }
    /// Final GR: the qualified unfused product/add order, without injection.
    /// xn/gates/products are F32[4,2560], mixed is F32[2560].
    pub fn gr_gate_mean_final_unfused_f32(
        &self,
        xn: &DeviceBuffer<'_>,
        gates: &DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::FinalGate,
            &[xn, gates, products, mixed],
            0.0,
            false,
        )
    }
    /// Inject shared block_out[2560] with four scalar inject values into a
    /// separate residual[4,2560] output. All values/storage are F32.
    pub fn gr_inject_residual_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        block_out: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectResidual,
            &[residual, block_out, inject, output],
            0.0,
            false,
        )
    }
    /// Same-element in-place variant of the exact same fixed injection slot.
    /// The mutable buffer is both R and R_out; no partial alias is admitted.
    pub fn gr_inject_residual_in_place_f32(
        &self,
        residual: &mut DeviceBuffer<'_>,
        block_out: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectResidual,
            &[residual, block_out, inject, residual],
            0.0,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn full_s2_bank_extent_and_output_refusals() {
        for operation in [Operation::MtpS2GateUpFull, Operation::MtpS2DownFull] {
            let layout = qwen_ffi::mtp_s2_full_layout(operation, 511).unwrap();
            // Distinct synthetic ranges; no707MB host/device allocation.
            let handles = std::array::from_fn(|i| {
                ffi::BufferHandle::synthetic(0x1_0000_0000 * (i as u64 + 1))
            });
            ranges_layout(operation, layout, handles, layout.bytes, false).unwrap();
            for i in 0..layout.count {
                for difference in [-1i64, 1] {
                    let mut bytes = layout.bytes;
                    bytes[i] = (bytes[i] as i64 + difference) as usize;
                    assert_eq!(
                        ranges_layout(operation, layout, handles, bytes, false),
                        Err(Error::InvalidQwenShape)
                    );
                }
                if i != 3 {
                    let mut aliased = handles;
                    aliased[3] = handles[i];
                    assert_eq!(
                        ranges_layout(operation, layout, aliased, layout.bytes, false),
                        Err(Error::OutputAliasesInput)
                    );
                }
            }
            // Full-bank slots are admitted only by their independent actual-GPU receipt.
            qwen_ffi::asset(operation)
                .expect("qualified full S2 asset")
                .validate(operation)
                .unwrap();
        }
    }

    #[test]
    fn mtp_new_ninth_output_and_scale_extent_refuse() {
        for operation in [
            Operation::MtpGrMlpDown,
            Operation::MtpGrMlpUp,
            Operation::MtpQuant2560,
            Operation::MtpQuant640,
            Operation::MtpS2GateUp,
            Operation::MtpS2Down,
            Operation::MtpS2Swiglu,
        ] {
            let layout = operation.layout();
            let handles =
                std::array::from_fn(|i| ffi::BufferHandle::synthetic((i as u64 + 1) * 0x1000000));
            ranges_layout(operation, layout, handles, layout.bytes, false).unwrap();
            for i in 0..layout.count {
                let mut short = layout.bytes;
                short[i] -= 1;
                assert_eq!(
                    ranges_layout(operation, layout, handles, short, false),
                    Err(Error::InvalidQwenShape)
                );
                if layout.outputs & (1 << i) != 0 {
                    let mut aliased = handles;
                    aliased[i] = handles[0];
                    assert_eq!(
                        ranges_layout(operation, layout, aliased, layout.bytes, false),
                        Err(Error::OutputAliasesInput)
                    );
                }
            }
        }
    }
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn kar_ple_qualified_receipt_corruption_refuses_before_mutation() {
        for operation in [Operation::KarPleScatter, Operation::KarPleDecode] {
            let qualified = qwen_ffi::asset(operation).unwrap();
            qualified.validate(operation).unwrap();
            for change in 0..4 {
                let mut invalid = Asset {
                    operation,
                    ptx: qualified.ptx,
                    receipt: qualified.receipt,
                    pin: qualified.pin,
                };
                match change {
                    0 => invalid.receipt.source_sha256[0] ^= 1,
                    1 => invalid.receipt.oracle_sha256[0] ^= 1,
                    2 => invalid.receipt.ptx_sha256[0] ^= 1,
                    _ => invalid.ptx = b"changed KAR PTX\0",
                }
                let backend = Mock::default();
                let cache = Cache::new();
                assert_eq!(
                    execute(&backend, &cache, &invalid, arguments(operation)),
                    Err(Error::UnsupportedQwenOperation)
                );
                assert!(backend.trace.borrow().is_empty());
                assert_eq!(ready(&cache), 0);
            }
        }
    }

    #[test]
    fn kar_ple_whole_spans_require_all_disjoint_allocations() {
        for (operation, value) in [
            (Operation::KarPleScatter, 16),
            (Operation::KarPleDecode, 65_535),
        ] {
            let layout = qwen_ffi::kar_ple_layout(operation, value).unwrap();
            let handles =
                std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
            assert_eq!(
                ranges_layout(operation, layout, handles, layout.bytes, false),
                Ok(())
            );
            for i in 0..layout.count {
                let mut short = layout.bytes;
                short[i] -= 1;
                assert_eq!(
                    ranges_layout(operation, layout, handles, short, false),
                    Err(Error::InvalidQwenShape)
                );
                if layout.align[i] > 1 {
                    let mut misaligned = handles;
                    misaligned[i] = ffi::BufferHandle::synthetic(handles[i].qwen_address() + 1);
                    assert_eq!(
                        ranges_layout(operation, layout, misaligned, layout.bytes, false),
                        Err(Error::InvalidQwenShape)
                    );
                }
                for j in i + 1..layout.count {
                    let mut alias = handles;
                    alias[j] = handles[i];
                    assert_eq!(
                        ranges_layout(operation, layout, alias, layout.bytes, false),
                        Err(Error::OutputAliasesInput)
                    );
                }
            }
            let mut overflow = handles;
            overflow[0] = ffi::BufferHandle::synthetic(u64::MAX - 63);
            assert_eq!(
                ranges_layout(operation, layout, overflow, layout.bytes, false),
                Err(Error::InvalidQwenShape)
            );
            assert_eq!(
                ranges_layout(operation, layout, handles, layout.bytes, true),
                Err(Error::OutputAliasesInput)
            );
        }
    }

    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    #[test]
    fn kar_ple_qualified_public_calls_refuse_unsupported_platform_preserve_owner_and_cache() {
        use crate::{Driver, FixedPairKernels, ProjectionKernels};
        use std::marker::PhantomData;
        let driver = Driver {
            api: Rc::new(ffi::Api),
            version: 0,
        };
        let context = Context {
            driver: &driver,
            handle: Some(ffi::ContextHandle::synthetic(1)),
            ordinal: 0,
            budget: 100_000_000,
            allocated: Cell::new(67_119_176),
            poisoned: Cell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| {
                Cell::<Option<ProjectionKernels>>::new(None)
            }),
            qwen_kernels: Cache::new(),
        };
        let buffer = |address, bytes| DeviceBuffer {
            context: &context,
            handle: Some(ffi::BufferHandle::synthetic(address)),
            bytes,
            _thread: PhantomData,
            borrowed: false,
        };
        let mut cache = buffer(0x10000000, 67_108_864);
        let mut updates = buffer(0x20000000, 56);
        let mut slots = buffer(0x30000000, 64);
        let mut books = buffer(0x40000000, 8);
        let mut out = buffer(0x50000000, 10_240);
        assert_eq!(
            context.kar_ple_scatter(&mut cache, &updates, 1),
            Err(Error::UnsupportedPlatform)
        );
        assert_eq!(
            context.kar_ple_decode(&cache, &slots, &books, &mut out),
            Err(Error::UnsupportedPlatform)
        );
        assert_eq!(context.allocated.get(), 67_119_176);
        assert!(!context.poisoned.get());
        assert!(
            context
                .qwen_kernels
                .slots
                .iter()
                .all(|slot| slot.get().is_none())
        );
        context.poisoned.set(true);
        assert_eq!(
            context.kar_ple_scatter(&mut cache, &updates, 1),
            Err(Error::ContextPoisoned)
        );
        context.poisoned.set(false);
        // Synthetic buffers never own real device allocations.
        for b in [&mut cache, &mut updates, &mut slots, &mut books, &mut out] {
            b.handle = None;
        }
    }

    #[test]
    fn qsa_new_preflight_checks_whole_spans_aliases_and_fixed_shared_memory() {
        for operation in qwen_ffi::QSA_OPERATIONS {
            let value = if operation == Operation::QsaAttend {
                2051
            } else {
                crate::MAX_CONTEXT_CELLS as u32 - 1
            };
            let layout = qwen_ffi::qsa_layout(operation, value).unwrap();
            let handles =
                std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
            assert_eq!(
                ranges_layout(operation, layout, handles, layout.bytes, false),
                Ok(())
            );
            for output in (0..layout.count).filter(|i| layout.outputs & (1 << i) != 0) {
                let mut short = layout.bytes;
                short[output] -= 1;
                assert_eq!(
                    ranges_layout(operation, layout, handles, short, false),
                    Err(Error::InvalidQwenShape)
                );
                for input in 0..layout.count {
                    if input == output {
                        continue;
                    }
                    let mut alias = handles;
                    alias[output] = handles[input];
                    assert_eq!(
                        ranges_layout(operation, layout, alias, layout.bytes, false),
                        Err(Error::OutputAliasesInput)
                    );
                }
            }
            let mut wrapped = handles;
            wrapped[0] = ffi::BufferHandle::synthetic(u64::MAX - 3);
            assert_eq!(
                ranges_layout(operation, layout, wrapped, layout.bytes, false),
                Err(Error::InvalidQwenShape)
            );
            let mut malformed = layout;
            malformed.shared_bytes = if layout.shared_bytes == 0 { 8332 } else { 0 };
            assert_eq!(
                ranges_layout(operation, malformed, handles, layout.bytes, false),
                Err(Error::InvalidQwenShape)
            );
            assert_eq!(
                ranges_layout(operation, layout, handles, layout.bytes, true),
                Err(Error::OutputAliasesInput)
            );
            qwen_ffi::asset(operation)
                .expect("qualified QSA component")
                .validate(operation)
                .unwrap();
        }
    }

    #[test]
    fn qsa_new_slots_keep_atomic_lookup_and_uncertain_completion_owners() {
        for operation in qwen_ffi::QSA_OPERATIONS {
            let asset = qwen_ffi::mock_asset(operation);
            let backend = Mock::default();
            let cache = Cache::new();
            execute(&backend, &cache, &asset, arguments(operation)).unwrap();
            execute(&backend, &cache, &asset, arguments(operation)).unwrap();
            assert_eq!(
                *backend.trace.borrow(),
                [
                    "push", "load", "lookup", "launch", "sync", "restore", "push", "launch",
                    "sync", "restore"
                ]
            );
            assert_eq!(ready(&cache), 1);
            let failed = Mock::fault(&["lookup", "unload"]);
            let cache = Cache::new();
            assert_eq!(
                execute(&failed, &cache, &asset, arguments(operation)),
                Err(nested(error("lookup"), error("unload")))
            );
            assert_eq!(ready(&cache), 0);
            assert!(failed.poison.get());
            assert_eq!(
                *failed.trace.borrow(),
                ["push", "load", "lookup", "unload", "restore"]
            );
            let failed = Mock::fault(&["launch", "sync", "restore"]);
            let cache = Cache::new();
            let drops = Rc::new(Cell::new(0));
            assert_eq!(
                execute(
                    &failed,
                    &cache,
                    &asset,
                    arguments(operation).observe_drop(Rc::clone(&drops))
                ),
                Err(nested(
                    nested(error("launch"), error("sync")),
                    error("restore")
                ))
            );
            assert_eq!(drops.get(), 0);
            assert!(failed.poison.get());
            let before = failed.trace.borrow().clone();
            assert_eq!(
                execute(&failed, &cache, &asset, arguments(operation)),
                Err(Error::ContextPoisoned)
            );
            assert_eq!(*failed.trace.borrow(), before);
            unload(&failed, &cache).unwrap();
            assert_eq!(*failed.trace.borrow(), before);
            assert_eq!(ready(&cache), 0);
        }
    }

    #[test]
    fn qsa_qualified_asset_receipts_refuse_corruption_before_cache_mutation() {
        for operation in qwen_ffi::QSA_OPERATIONS {
            let asset = qwen_ffi::asset(operation).expect("thirteen qualified fixed entries");
            asset.validate(operation).unwrap();
            let original_bytes = asset.ptx;
            let mut invalid = Asset {
                operation,
                ptx: original_bytes,
                receipt: asset.receipt,
                pin: asset.pin,
            };
            invalid.receipt.ptx_sha256[0] ^= 1;
            let backend = Mock::default();
            let cache = Cache::new();
            assert_eq!(
                execute(&backend, &cache, &invalid, arguments(operation)),
                Err(Error::UnsupportedQwenOperation)
            );
            assert!(backend.trace.borrow().is_empty());
            assert_eq!(ready(&cache), 0);

            invalid.receipt = asset.receipt;
            invalid.ptx = b"changed PTX\0";
            assert_eq!(
                execute(&backend, &cache, &invalid, arguments(operation)),
                Err(Error::UnsupportedQwenOperation)
            );
            assert!(backend.trace.borrow().is_empty());
            assert_eq!(ready(&cache), 0);

            // A real admitted pin still follows the inherited lookup/restore
            // failure path and cannot publish a partly resolved kernel.
            let failed = Mock::fault(&["lookup"]);
            assert!(execute(&failed, &cache, asset, arguments(operation)).is_err());
            assert_eq!(
                *failed.trace.borrow(),
                ["push", "load", "lookup", "unload", "restore"]
            );
            assert_eq!(ready(&cache), 0);
            assert!(!failed.poison.get());
        }
    }

    const MOE_OPERATIONS: [Operation; 4] = [
        Operation::MoeSwiglu,
        Operation::MoeSharedScalar,
        Operation::MoeSharedScale,
        Operation::MoeCombine,
    ];

    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    #[test]
    fn moe_qualified_methods_refuse_unsupported_platform_without_mutation() {
        use crate::{Driver, FixedPairKernels, ProjectionKernels};
        use std::marker::PhantomData;
        let driver = Driver {
            api: Rc::new(ffi::Api),
            version: 0,
        };
        let context = Context {
            driver: &driver,
            handle: Some(ffi::ContextHandle::synthetic(1)),
            ordinal: 0,
            budget: 1_000_000,
            allocated: Cell::new(99),
            poisoned: Cell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| {
                Cell::<Option<ProjectionKernels>>::new(None)
            }),
            qwen_kernels: Cache::new(),
        };
        for operation in MOE_OPERATIONS {
            let layout = operation.layout();
            let mut buffers: Vec<_> = (0..layout.count)
                .map(|i| DeviceBuffer {
                    context: &context,
                    handle: Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))),
                    bytes: layout.bytes[i],
                    _thread: PhantomData,
                    borrowed: false,
                })
                .collect();
            let (inputs, outputs) = buffers.split_at_mut(layout.count - 1);
            let result = match operation {
                Operation::MoeSwiglu => {
                    context.moe_swiglu_f32(&inputs[0], &inputs[1], &mut outputs[0])
                }
                Operation::MoeSharedScalar => {
                    context.moe_shared_scalar_f32_bf16(&inputs[0], &inputs[1], &mut outputs[0])
                }
                Operation::MoeSharedScale => {
                    context.moe_shared_scale_f32(&inputs[0], &inputs[1], &mut outputs[0])
                }
                Operation::MoeCombine => {
                    context.moe_combine_f64(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0])
                }
                _ => unreachable!("four frozen MoE methods"),
            };
            assert_eq!(result, Err(Error::UnsupportedPlatform));
            assert_eq!(context.allocated.get(), 99);
            assert_eq!(ready(&context.qwen_kernels), 0);
            assert!(!context.poisoned.get());
            for (i, buffer) in buffers.iter_mut().enumerate() {
                assert!(
                    buffer.handle == Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)))
                );
                assert_eq!(buffer.bytes, layout.bytes[i]);
                // Synthetic owners have no CUDA allocation to free.
                buffer.handle = None;
            }
        }
    }

    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    #[test]
    fn qsa_qualified_public_slots_refuse_platform_without_owner_mutation() {
        use crate::{Driver, FixedPairKernels, ProjectionKernels};
        use std::marker::PhantomData;
        let driver = Driver {
            api: Rc::new(ffi::Api),
            version: 0,
        };
        let make_context = || Context {
            driver: &driver,
            handle: Some(ffi::ContextHandle::synthetic(1)),
            ordinal: 0,
            budget: 1_000_000,
            allocated: Cell::new(99),
            poisoned: Cell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| {
                Cell::<Option<ProjectionKernels>>::new(None)
            }),
            qwen_kernels: Cache::new(),
        };
        let context = make_context();
        let other = make_context();
        for operation in qwen_ffi::QSA_OPERATIONS {
            let layout = operation.layout();
            let mut buffers: Vec<_> = (0..layout.count)
                .map(|i| DeviceBuffer {
                    context: &context,
                    handle: Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))),
                    bytes: layout.bytes[i],
                    _thread: PhantomData,
                    borrowed: false,
                })
                .collect();
            let (inputs, outputs) = buffers.split_at_mut(layout.outputs.trailing_zeros() as usize);
            let result = match operation {
                Operation::QsaSplit => {
                    let (q, gate) = outputs.split_at_mut(1);
                    context.qsa_split_q_gate(&inputs[0], &mut q[0], &mut gate[0])
                }
                Operation::QsaNormQ => context.qsa_norm_q(&inputs[0], &inputs[1], &mut outputs[0]),
                Operation::QsaNormK => context.qsa_norm_k(&inputs[0], &inputs[1], &mut outputs[0]),
                Operation::QsaNormIndexQ => {
                    context.qsa_norm_index_q(&inputs[0], &inputs[1], &mut outputs[0])
                }
                Operation::QsaRopeQ => context.qsa_rope_q(&inputs[0], 0, &mut outputs[0]),
                Operation::QsaRopeK => context.qsa_rope_k(&inputs[0], 0, &mut outputs[0]),
                Operation::QsaRopeIndexQ => {
                    context.qsa_rope_index_q(&inputs[0], 0, &mut outputs[0])
                }
                Operation::QsaIndexAppend => {
                    context.qsa_index_append(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0], 0)
                }
                Operation::QsaPackKv => {
                    let (k, v) = outputs.split_at_mut(1);
                    context.qsa_pack_kv(&inputs[0], &inputs[1], &mut k[0], &mut v[0])
                }
                Operation::QsaBlockScores => {
                    context.qsa_block_scores(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0], 0)
                }
                Operation::QsaBlockTopk => context.qsa_block_topk(&inputs[0], &mut outputs[0], 0),
                Operation::QsaAttend => {
                    context.qsa_attend(&inputs[0], &inputs[1], &inputs[2], &mut outputs[0], 1)
                }
                Operation::QsaGate => context.qsa_gate_f32(&inputs[0], &inputs[1], &mut outputs[0]),
                _ => unreachable!("exact thirteen QSA methods"),
            };
            assert_eq!(result, Err(Error::UnsupportedPlatform));
            let mut foreign = DeviceBuffer {
                context: &other,
                handle: Some(ffi::BufferHandle::synthetic(0x90000000)),
                bytes: layout.bytes[0],
                _thread: PhantomData,
                borrowed: false,
            };
            assert_eq!(
                context.qsa_call(operation, &[&foreign], 0),
                Err(Error::ContextMismatch)
            );
            foreign.handle = None;
            context.poisoned.set(true);
            let refs: Vec<_> = buffers.iter().collect();
            assert_eq!(
                context.qsa_call(operation, &refs, 0),
                Err(Error::ContextPoisoned)
            );
            context.poisoned.set(false);
            assert_eq!(context.allocated.get(), 99);
            assert_eq!(ready(&context.qwen_kernels), 0);
            assert!(!context.poisoned.get());
            for (i, buffer) in buffers.iter_mut().enumerate() {
                assert!(
                    buffer.handle == Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)))
                );
                assert_eq!(buffer.bytes, layout.bytes[i]);
                // Synthetic owners have no CUDA allocation to free.
                buffer.handle = None;
            }
        }
    }

    #[test]
    fn moe_new_preflight_requires_exact_disjoint_owner_spans() {
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)));
        for operation in MOE_OPERATIONS {
            let layout = operation.layout();
            assert_eq!(ranges(operation, handles, layout.bytes, false), Ok(()));
            for index in 0..layout.count {
                let mut short = layout.bytes;
                short[index] -= 1;
                assert_eq!(
                    ranges(operation, handles, short, false),
                    Err(Error::InvalidQwenShape)
                );
                for address in [handles[index].qwen_address() + 1, u64::MAX - 1] {
                    let mut wrong = handles;
                    wrong[index] = ffi::BufferHandle::synthetic(address);
                    assert_eq!(
                        ranges(operation, wrong, layout.bytes, false),
                        Err(Error::InvalidQwenShape)
                    );
                }
            }
            let output = layout.count - 1;
            for input in 0..output {
                let mut aliased = handles;
                aliased[output] = handles[input];
                assert_eq!(
                    ranges(operation, aliased, layout.bytes, false),
                    Err(Error::OutputAliasesInput)
                );
            }
            assert_eq!(
                ranges(operation, handles, layout.bytes, true),
                Err(Error::OutputAliasesInput)
            );
        }
    }

    #[test]
    fn moe_new_slots_cache_atomically_and_keep_launch_sync_restore_order() {
        for operation in MOE_OPERATIONS {
            let backend = Mock::default();
            let cache = Cache::new();
            let asset = qwen_ffi::mock_asset(operation);
            execute(&backend, &cache, &asset, arguments(operation)).unwrap();
            execute(&backend, &cache, &asset, arguments(operation)).unwrap();
            assert_eq!(
                *backend.trace.borrow(),
                [
                    "push", "load", "lookup", "launch", "sync", "restore", "push", "launch",
                    "sync", "restore"
                ]
            );
            assert_eq!(ready(&cache), 1);

            let backend = Mock::fault(&["lookup", "unload", "restore"]);
            let cache = Cache::new();
            assert_eq!(
                execute(&backend, &cache, &asset, arguments(operation)),
                Err(nested(
                    nested(error("lookup"), error("unload")),
                    error("restore")
                ))
            );
            assert_eq!(ready(&cache), 0);
            assert_eq!(
                *backend.trace.borrow(),
                ["push", "load", "lookup", "unload", "restore"]
            );
            assert!(backend.poisoned());

            let backend = Mock::fault(&["launch", "sync", "restore"]);
            let cache = Cache::new();
            assert_eq!(
                execute(&backend, &cache, &asset, arguments(operation)),
                Err(nested(
                    nested(error("launch"), error("sync")),
                    error("restore")
                ))
            );
            assert_eq!(
                *backend.trace.borrow(),
                ["push", "load", "lookup", "launch", "sync", "restore"]
            );
            assert!(backend.poisoned());
            assert!(backend.retained.get() > 0);
            let trace = backend.trace.borrow().clone();
            assert_eq!(
                execute(&backend, &cache, &asset, arguments(operation)),
                Err(Error::ContextPoisoned)
            );
            assert_eq!(*backend.trace.borrow(), trace);
        }
    }

    #[test]
    fn gdn_fixed_abi_keeps_recurrent_order_and_refuses_prior_output_alias() {
        let operation = Operation::GdnStep;
        let layout = operation.layout();
        assert_eq!(
            layout.bytes,
            [3145728, 8192, 8192, 24576, 192, 192, 3145728, 24576, 0]
        );
        assert_eq!(
            (layout.grid, layout.grid_z, layout.block, layout.block_y),
            (48, 32, 32, 4)
        );
        assert_eq!((layout.count, layout.outputs), (8, 0b11000000));
        let handles =
            std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1)));
        assert_eq!(
            ranges_layout(operation, layout, handles, layout.bytes, false),
            Ok(())
        );
        let mut aliased = handles;
        aliased[6] = handles[0];
        assert_eq!(
            ranges_layout(operation, layout, aliased, layout.bytes, false),
            Err(Error::OutputAliasesInput)
        );
        let mut shortened = layout.bytes;
        shortened[7] -= 4;
        assert_eq!(
            ranges_layout(operation, layout, handles, shortened, false),
            Err(Error::InvalidQwenShape)
        );
        qwen_ffi::asset(operation)
            .expect("separately admitted163 component")
            .validate(operation)
            .unwrap();
    }

    #[derive(Default)]
    struct Mock {
        trace: RefCell<Vec<&'static str>>,
        faults: Vec<&'static str>,
        poison: Cell<bool>,
        retained: Cell<usize>,
    }
    impl Mock {
        fn fault(faults: &[&'static str]) -> Self {
            Self {
                faults: faults.to_vec(),
                ..Self::default()
            }
        }
        fn call(&self, operation: &'static str) -> Result<()> {
            self.trace.borrow_mut().push(operation);
            if self.faults.contains(&operation) {
                Err(Error::Driver {
                    operation,
                    code: 71,
                })
            } else {
                Ok(())
            }
        }
    }
    impl Backend for Mock {
        fn poisoned(&self) -> bool {
            self.poison.get()
        }
        fn poison(&self) {
            self.poison.set(true);
        }
        fn retain_driver(&self) {
            self.retained.set(self.retained.get() + 1);
        }
        fn push(&self) -> Result<()> {
            self.call("push")
        }
        fn restore(&self) -> Result<()> {
            self.call("restore")
        }
        fn load(&self, _: &Asset) -> Result<ffi::ModuleHandle> {
            self.call("load")?;
            ffi::ModuleHandle::qwen_success(if self.faults.contains(&"null_module") {
                0
            } else {
                11
            })
        }
        fn resolve(
            &self,
            _: ffi::ModuleHandle,
            operation: Operation,
        ) -> Result<ffi::FunctionHandle> {
            self.call("lookup")?;
            if operation == Operation::MtpDenseMerge && self.faults.contains(&"lookup_merge") {
                return Err(error("lookup_merge"));
            }
            ffi::FunctionHandle::qwen_success(if self.faults.contains(&"null_function") {
                0
            } else {
                22
            })
        }
        fn unload(&self, _: ffi::ModuleHandle) -> Result<()> {
            self.call("unload")
        }
        fn launch(&self, _: ffi::FunctionHandle, _: Operation, _: &mut Arguments) -> Result<()> {
            self.call("launch")
        }
        fn synchronize(&self) -> Result<()> {
            self.call("sync")
        }
    }
    fn arguments(op: Operation) -> Arguments {
        Arguments::new(
            op,
            [
                0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000,
                0x8000000, 0x9000000,
            ]
            .map(ffi::BufferHandle::synthetic),
            1e-6,
        )
    }
    fn ready(cache: &Cache) -> usize {
        cache.slots.iter().filter(|s| s.get().is_some()).count()
    }
    fn error(operation: &'static str) -> Error {
        Error::Driver {
            operation,
            code: 71,
        }
    }
    fn nested(primary: Error, secondary: Error) -> Error {
        Error::Multiple {
            primary: Box::new(primary),
            secondary: Box::new(secondary),
        }
    }
    #[test]
    fn qwen_fixed_slots_atomic_cache_and_no_quantizer() {
        let backend = Mock::default();
        let cache = Cache::new();
        for op in OPERATIONS {
            let asset = qwen_ffi::mock_asset(op);
            execute(&backend, &cache, &asset, arguments(op)).unwrap();
            execute(&backend, &cache, &asset, arguments(op)).unwrap();
        }
        assert_eq!(ready(&cache), OPERATIONS.len());
        let trace = backend.trace.borrow();
        assert_eq!(
            trace.iter().filter(|&&x| x == "load").count(),
            OPERATIONS.len()
        );
        assert_eq!(
            trace.iter().filter(|&&x| x == "lookup").count(),
            OPERATIONS.len()
        );
        assert_eq!(
            trace.iter().filter(|&&x| x == "launch").count(),
            2 * OPERATIONS.len()
        );
        assert_eq!(
            trace.iter().filter(|&&x| x == "sync").count(),
            2 * OPERATIONS.len()
        );
        drop(trace);
        unload(&backend, &cache).unwrap();
        unload(&backend, &cache).unwrap();
        assert_eq!(ready(&cache), 0);
        assert_eq!(
            backend
                .trace
                .borrow()
                .iter()
                .filter(|&&x| x == "unload")
                .count(),
            OPERATIONS.len()
        );
    }
    #[test]
    fn qwen_load_lookup_faults_never_publish_partial_slot() {
        for op in OPERATIONS {
            for fault in ["push", "load", "lookup"] {
                let backend = Mock::fault(&[fault]);
                let cache = Cache::new();
                let other = (op as usize + 1) % OPERATIONS.len();
                cache.slots[other].set(Some(FixedKernel {
                    module: ffi::ModuleHandle::synthetic(99),
                    function: ffi::FunctionHandle::synthetic(100),
                }));
                let asset = qwen_ffi::mock_asset(op);
                assert_eq!(
                    execute(&backend, &cache, &asset, arguments(op)),
                    Err(error(fault))
                );
                assert!(cache.slots[op as usize].get().is_none());
                assert!(cache.slots[other].get().is_some());
                let expected = match fault {
                    "push" => vec!["push"],
                    "load" => vec!["push", "load", "restore"],
                    _ => vec!["push", "load", "lookup", "unload", "restore"],
                };
                assert_eq!(*backend.trace.borrow(), expected);
                assert!(!backend.poison.get());
            }
        }
    }
    #[test]
    fn qwen_success_codes_with_null_handles_still_refuse_atomically() {
        for op in OPERATIONS {
            for (fault, label, expected_trace) in [
                (
                    "null_module",
                    "cuModuleLoadData",
                    vec!["push", "load", "restore"],
                ),
                (
                    "null_function",
                    "cuModuleGetFunction",
                    vec!["push", "load", "lookup", "unload", "restore"],
                ),
            ] {
                let backend = Mock::fault(&[fault]);
                let cache = Cache::new();
                assert_eq!(
                    execute(&backend, &cache, &qwen_ffi::mock_asset(op), arguments(op)),
                    Err(Error::InvalidDriverValue(label))
                );
                assert_eq!(ready(&cache), 0);
                assert_eq!(*backend.trace.borrow(), expected_trace);
                assert!(!backend.poisoned());
            }
        }
    }
    #[test]
    fn qwen_partial_init_unload_and_restore_errors_are_ordered() {
        let backend = Mock::fault(&["lookup", "unload", "restore"]);
        let cache = Cache::new();
        let asset = qwen_ffi::mock_asset(Operation::Down);
        assert_eq!(
            execute(&backend, &cache, &asset, arguments(Operation::Down)),
            Err(nested(
                nested(error("lookup"), error("unload")),
                error("restore")
            ))
        );
        assert_eq!(ready(&cache), 0);
        assert!(backend.poison.get());
        assert!(backend.retained.get() > 0);
        let trace = backend.trace.borrow().clone();
        assert_eq!(
            execute(&backend, &cache, &asset, arguments(Operation::Down)),
            Err(Error::ContextPoisoned)
        );
        assert_eq!(*backend.trace.borrow(), trace);
        unload(&backend, &cache).unwrap();
        assert_eq!(*backend.trace.borrow(), trace);
    }
    #[test]
    fn qwen_attempted_launch_always_syncs_and_uncertainty_never_retries() {
        for op in OPERATIONS {
            for mask in 0..8 {
                let faults: Vec<_> = ["launch", "sync", "restore"]
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, label)| {
                        if mask & (1 << i) != 0 {
                            Some(label)
                        } else {
                            None
                        }
                    })
                    .collect();
                let backend = Mock::fault(&faults);
                let cache = Cache::new();
                let asset = qwen_ffi::mock_asset(op);
                let expected = faults
                    .iter()
                    .map(|&label| error(label))
                    .reduce(nested)
                    .map_or(Ok(()), Err);
                let drops = Rc::new(Cell::new(0));
                assert_eq!(
                    execute(
                        &backend,
                        &cache,
                        &asset,
                        arguments(op).observe_drop(Rc::clone(&drops))
                    ),
                    expected
                );
                assert_eq!(
                    *backend.trace.borrow(),
                    vec!["push", "load", "lookup", "launch", "sync", "restore"]
                );
                assert_eq!(backend.poison.get(), mask & 6 != 0);
                assert_eq!(drops.get(), usize::from(mask & 6 == 0));
                if mask & 6 != 0 {
                    assert!(backend.retained.get() > 0);
                    assert_eq!(
                        execute(&backend, &cache, &asset, arguments(op)),
                        Err(Error::ContextPoisoned)
                    );
                    unload(&backend, &cache).unwrap();
                    unload(&backend, &cache).unwrap();
                    assert_eq!(backend.trace.borrow().len(), 6);
                    assert_eq!(ready(&cache), 0);
                }
            }
        }
    }
    #[test]
    fn qwen_failed_teardown_consumes_once_and_retains_other_slots() {
        for fault in ["push", "unload", "restore"] {
            let backend = Mock::default();
            let cache = Cache::new();
            for op in [Operation::Down, Operation::Up] {
                execute(&backend, &cache, &qwen_ffi::mock_asset(op), arguments(op)).unwrap();
            }
            let faulty = Mock::fault(&[fault]);
            assert_eq!(unload(&faulty, &cache), Err(error(fault)));
            assert!(faulty.poison.get());
            assert_eq!(ready(&cache), 0);
            let trace = faulty.trace.borrow().clone();
            unload(&faulty, &cache).unwrap();
            assert_eq!(*faulty.trace.borrow(), trace);
            assert!(trace.iter().filter(|&&x| x == "unload").count() <= 1);
        }
    }
    #[test]
    fn qwen_receipt_refusal_precedes_any_backend_mutation() {
        for op in OPERATIONS {
            qwen_ffi::asset(op)
                .expect("admitted component")
                .validate(op)
                .unwrap();
            for change in 0..9 {
                let mut asset = qwen_ffi::mock_asset(op);
                match change {
                    0 => asset.receipt.version = 2,
                    1 => asset.receipt.abi_version = 2,
                    2 => asset.receipt.topology[0] += 1,
                    3 => asset.receipt.source_sha256[0] ^= 1,
                    4 => asset.receipt.ptx_sha256[0] ^= 1,
                    5 => asset.receipt.oracle_sha256[0] ^= 1,
                    6 => asset.receipt.compiler = "sentinel credential/path/prompt",
                    7 => asset.ptx = b"wrong frozen bytes\0",
                    _ => asset.operation = OPERATIONS[(op as usize + 1) % OPERATIONS.len()],
                }
                let backend = Mock::default();
                let cache = Cache::new();
                let result = if change == 8 {
                    asset.validate(op)
                } else {
                    execute(&backend, &cache, &asset, arguments(op))
                };
                assert_eq!(result, Err(Error::UnsupportedQwenOperation));
                assert!(backend.trace.borrow().is_empty());
                assert_eq!(ready(&cache), 0);
                assert!(!format!("{}", result.unwrap_err()).contains("sentinel"));
            }
        }
    }
    #[test]
    fn qwen_exact_shapes_alignment_endpoints_aliases_and_signed_byte_boundary() {
        assert!(native_span(i32::MAX as usize + 1).is_ok());
        assert_eq!(native_span(2_147_483_808), Err(Error::InvalidQwenShape));
        assert_eq!(native_span(0), Err(Error::InvalidQwenShape));
        for op in OPERATIONS {
            // 256 MiB spacing keeps every synthetic range disjoint, including
            // the 64 MiB first buffer of KarPleScatter.
            let handles =
                std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
            let bytes = op.layout().bytes;
            assert!(ranges(op, handles, bytes, false).is_ok());
            for i in 0..op.layout().count {
                let mut wrong = bytes;
                wrong[i] = wrong[i].saturating_sub(1);
                assert_eq!(
                    ranges(op, handles, wrong, false),
                    Err(Error::InvalidQwenShape)
                );
                for address in [0, u64::MAX - 3, handles[i].qwen_address() + 1] {
                    // A byte-aligned buffer (KAR PLE) has no misalignment case.
                    if address == handles[i].qwen_address() + 1 && op.layout().align[i] == 1 {
                        continue;
                    }
                    let mut wrong = handles;
                    wrong[i] = ffi::BufferHandle::synthetic(address);
                    assert_eq!(
                        ranges(op, wrong, bytes, false),
                        Err(Error::InvalidQwenShape)
                    );
                }
            }
            for i in 0..op.layout().count {
                for j in i + 1..op.layout().count {
                    if op.layout().outputs & ((1 << i) | (1 << j)) == 0 {
                        continue;
                    }
                    let mut wrong = handles;
                    wrong[j] = wrong[i];
                    assert_eq!(
                        ranges(op, wrong, bytes, false),
                        Err(Error::OutputAliasesInput)
                    );
                    // Offset by a step that keeps buffer j aligned.
                    let step = 8.max(op.layout().align[j]);
                    if (bytes[i].min(bytes[j]) as u64) > step {
                        wrong[j] = ffi::BufferHandle::synthetic(wrong[i].qwen_address() + step);
                        assert_eq!(
                            ranges(op, wrong, bytes, false),
                            Err(Error::OutputAliasesInput)
                        );
                    }
                }
            }
            let mut inplace = handles;
            inplace[3] = inplace[0];
            if op == Operation::InjectResidual {
                assert!(ranges(op, inplace, bytes, true).is_ok());
                inplace[3] = ffi::BufferHandle::synthetic(inplace[0].qwen_address() + 4);
                assert_eq!(
                    ranges(op, inplace, bytes, true),
                    Err(Error::OutputAliasesInput)
                );
            } else {
                assert_eq!(
                    ranges(op, handles, bytes, true),
                    Err(Error::OutputAliasesInput)
                );
            }
        }
    }
    #[test]
    fn qwen_bf16_structural_geometry_and_wide_address_admission() {
        // These are new checks of the new host selector, not numerical tests
        // of previously qualified CUDA. Strict improvements preserve ties.
        for (n, block) in [
            (2, 32),
            (66, 64),
            (130, 96),
            (194, 128),
            (258, 160),
            (322, 192),
            (386, 224),
            (450, 256),
            (640, 160),
            (2560, 256),
        ] {
            let layout = qwen_ffi::bf16_layout(3, n).unwrap();
            assert_eq!(layout.block, block);
            assert_eq!(layout.grid, 3);
            assert_eq!(layout.bytes, [6 * n, 4 * n, 12, 0, 0, 0, 0, 0, 0]);
        }
        for (n, block) in [
            (64, 32),
            (128, 64),
            (192, 96),
            (256, 128),
            (320, 160),
            (384, 192),
            (448, 224),
            (512, 256),
        ] {
            assert_eq!(qwen_ffi::bf16_layout(1, n).unwrap().block, block);
        }
        for (m, n) in [
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 3),
            (usize::MAX, 2),
            (1, usize::MAX),
            (i32::MAX as usize + 1, 2),
            (1, i32::MAX as usize + 1),
        ] {
            assert!(matches!(
                qwen_ffi::bf16_layout(m, n),
                Err(Error::InvalidBf16ProjectionShape)
            ));
        }
        let handles = [
            0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000, 0x8000000,
            0,
        ]
        .map(ffi::BufferHandle::synthetic);
        let layout = qwen_ffi::bf16_layout(3, 66).unwrap();
        let mut overlap = handles;
        overlap[2] = ffi::BufferHandle::synthetic(overlap[0].qwen_address() + 8);
        assert_eq!(
            ranges_layout(Operation::Bf16, layout, overlap, layout.bytes, false),
            Err(Error::OutputAliasesInput)
        );
        let large = qwen_ffi::bf16_layout(1_048_577, 1024).unwrap();
        assert!(large.bytes[0] > i32::MAX as usize);
        let wide = [
            0x100000000,
            0x300000000,
            0x400000000,
            0x500000000,
            0x600000000,
            0x700000000,
            0x800000000,
            0x900000000,
            0,
        ]
        .map(ffi::BufferHandle::synthetic);
        assert!(ranges_layout(Operation::Bf16, large, wide, large.bytes, false).is_ok());
    }
    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    #[test]
    fn qwen_actual_owner_poison_missing_budget_refusal_and_retained_charge() {
        use crate::{Driver, FixedPairKernels, ProjectionKernels};
        use std::marker::PhantomData;
        let driver = Driver {
            api: Rc::new(ffi::Api),
            version: 0,
        };
        let make_context = || Context {
            driver: &driver,
            handle: Some(ffi::ContextHandle::synthetic(1)),
            ordinal: 0,
            budget: 100_000_000,
            allocated: Cell::new(99),
            poisoned: Cell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| {
                Cell::<Option<ProjectionKernels>>::new(None)
            }),
            qwen_kernels: Cache::new(),
        };
        let context = make_context();
        let other = make_context();
        for op in OPERATIONS {
            let layout = op.layout();
            let asset = qwen_ffi::mock_asset(op);
            let make_buffer = |i: usize| DeviceBuffer {
                context: &context,
                handle: Some(ffi::BufferHandle::synthetic(0x10000000 * (i + 1) as u64)),
                bytes: layout.bytes[i],
                _thread: PhantomData,
                borrowed: false,
            };
            let mut storage: Vec<_> = (0..layout.count).map(make_buffer).collect();
            let call = |buffers: &[&DeviceBuffer<'_>], qualified: bool, epsilon: f32| {
                admission(
                    &context,
                    buffers,
                    Admission {
                        operation: op,
                        layout: Ok(layout),
                        asset: if qualified { Some(&asset) } else { None },
                        epsilon,
                        in_place: false,
                    },
                )
            };
            let refs: Vec<_> = storage.iter().collect();
            assert!(call(&refs, true, 1e-6).is_ok());
            assert!(matches!(
                call(&refs, false, 1e-6),
                Err(Error::UnsupportedQwenOperation)
            ));
            context.poisoned.set(true);
            assert!(matches!(
                call(&refs, true, 1e-6),
                Err(Error::ContextPoisoned)
            ));
            context.poisoned.set(false);
            let foreign = DeviceBuffer {
                context: &other,
                handle: Some(ffi::BufferHandle::synthetic(0x6000000)),
                bytes: layout.bytes[0],
                _thread: PhantomData,
                borrowed: false,
            };
            let mut foreign_refs = refs.clone();
            foreign_refs[0] = &foreign;
            assert!(matches!(
                call(&foreign_refs, true, 1e-6),
                Err(Error::ContextMismatch)
            ));
            context.allocated.set(context.budget + 1);
            assert!(matches!(
                call(&refs, true, 1e-6),
                Err(Error::BudgetExceeded)
            ));
            context.allocated.set(99);
            if op == Operation::Norm {
                for eps in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
                    assert!(matches!(
                        call(&refs, true, eps),
                        Err(Error::InvalidQwenShape)
                    ));
                }
                for eps in [0.0, -0.0, 1e-6] {
                    assert!(call(&refs, true, eps).is_ok());
                }
            }
            assert_eq!(ready(&context.qwen_kernels), 0);
            assert_eq!(context.allocated.get(), 99);
            drop(foreign_refs);
            drop(refs);
            storage[0].handle = None;
            assert!(matches!(
                call(&storage.iter().collect::<Vec<_>>(), true, 1e-6),
                Err(Error::ContextPoisoned)
            ));
            context.poisoned.set(true);
            other.poisoned.set(true);
            let last = storage.pop().unwrap();
            assert_eq!(last.release(), Err(Error::ContextPoisoned));
            assert_eq!(context.allocated.get(), 99);
            drop(storage);
            drop(foreign);
            context.poisoned.set(false);
            other.poisoned.set(false);
        }
    }
    #[test]
    fn mtp_new_exact_dense_and_input_ranges_fail_closed() {
        for operation in [
            Operation::MtpEmbeddingNorm,
            Operation::MtpHiddenNorm,
            Operation::MtpBroadcast,
            Operation::MtpDenseChunk,
            Operation::MtpDenseMerge,
        ] {
            let layout = if matches!(
                operation,
                Operation::MtpDenseChunk | Operation::MtpDenseMerge
            ) {
                qwen_ffi::mtp_dense_layout(operation, 262143).unwrap()
            } else {
                operation.layout()
            };
            let handles =
                std::array::from_fn(|i| ffi::BufferHandle::synthetic(0x10000000 * (i as u64 + 1)));
            assert_eq!(
                ranges_layout(operation, layout, handles, layout.bytes, false),
                Ok(())
            );
            for i in 0..layout.count {
                let mut short = layout.bytes;
                short[i] -= 1;
                assert_eq!(
                    ranges_layout(operation, layout, handles, short, false),
                    Err(Error::InvalidQwenShape)
                );
                let mut wrong = handles;
                wrong[i] = ffi::BufferHandle::synthetic(handles[i].qwen_address() + 1);
                assert_eq!(
                    ranges_layout(operation, layout, wrong, layout.bytes, false),
                    Err(Error::InvalidQwenShape)
                );
            }
            let first_output = layout.outputs.trailing_zeros() as usize;
            let mut overlap = handles;
            overlap[first_output] = handles[0];
            assert_eq!(
                ranges_layout(operation, layout, overlap, layout.bytes, false),
                Err(Error::OutputAliasesInput)
            );
        }
    }

    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    #[test]
    fn mtp_new_public_dense_preflight_preserves_owners_on_refusal() {
        use crate::{Driver, FixedPairKernels, ProjectionKernels};
        use std::marker::PhantomData;
        let driver = Driver {
            api: Rc::new(ffi::Api),
            version: 0,
        };
        let context = Context {
            driver: &driver,
            handle: Some(ffi::ContextHandle::synthetic(1)),
            ordinal: 0,
            budget: 100000,
            allocated: Cell::new(99),
            poisoned: Cell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::<Option<FixedPairKernels>>::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| {
                Cell::<Option<ProjectionKernels>>::new(None)
            }),
            qwen_kernels: Cache::new(),
        };
        let layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, 0).unwrap();
        let mut buffers: Vec<_> = [layout.bytes[0], layout.bytes[1], layout.bytes[2], 24576]
            .iter()
            .enumerate()
            .map(|(i, bytes)| DeviceBuffer {
                context: &context,
                handle: Some(ffi::BufferHandle::synthetic(0x1000000 * (i as u64 + 1))),
                bytes: *bytes,
                _thread: PhantomData,
                borrowed: false,
            })
            .collect();
        let (inputs, out) = buffers.split_at_mut(3);
        assert_eq!(
            context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], crate::MAX_CONTEXT_CELLS as u32),
            Err(Error::InvalidQwenShape)
        );
        let prior = out[0].bytes;
        out[0].bytes -= 4;
        assert_eq!(
            context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], 0),
            Err(Error::InvalidQwenShape)
        );
        out[0].bytes = prior;
        context.allocated.set(99999);
        assert_eq!(
            context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], 0),
            Err(Error::BudgetExceeded)
        );
        context.allocated.set(99);
        assert_eq!(
            context.mtp_dense_attend_f16(&inputs[0], &inputs[1], &inputs[2], &mut out[0], 0),
            Err(Error::UnsupportedPlatform)
        );
        assert_eq!(context.allocated.get(), 99);
        assert!(!context.poisoned.get());
        assert_eq!(ready(&context.qwen_kernels), 0);
        for buffer in buffers.iter_mut() {
            buffer.handle = None;
        }
    }
    #[test]
    fn mtp_new_pair_second_lookup_and_restore_failures_publish_nothing() {
        let chunk = qwen_ffi::asset(Operation::MtpDenseChunk).unwrap();
        let merge = qwen_ffi::asset(Operation::MtpDenseMerge).unwrap();
        for faults in [
            &["lookup_merge"][..],
            &["lookup_merge", "unload"][..],
            &["restore"][..],
        ] {
            let backend = Mock::fault(faults);
            let cache = Cache::new();
            assert!(prepare_pair(&backend, &cache, [chunk, merge]).is_err());
            assert_eq!(ready(&cache), 0);
            let trace = backend.trace.borrow();
            assert!(!trace.contains(&"launch"));
            assert!(!trace.contains(&"sync"));
            assert_eq!(trace.iter().filter(|&&v| v == "load").count(), 2);
            assert_eq!(trace.iter().filter(|&&v| v == "lookup").count(), 2);
            assert_eq!(trace.iter().filter(|&&v| v == "restore").count(), 1);
            if faults.len() == 1 && faults[0] == "lookup_merge" {
                assert_eq!(trace.iter().filter(|&&v| v == "unload").count(), 2);
                assert!(!backend.poisoned());
            } else {
                assert!(backend.poisoned());
                assert!(backend.retained.get() > 0);
            }
        }
        let backend = Mock::default();
        let cache = Cache::new();
        prepare_pair(&backend, &cache, [chunk, merge]).unwrap();
        assert_eq!(ready(&cache), 2);
        prepare_pair(&backend, &cache, [chunk, merge]).unwrap();
        assert_eq!(
            backend
                .trace
                .borrow()
                .iter()
                .filter(|&&v| v == "load")
                .count(),
            2
        );
    }
}

#[path = "batch_gr_preview.rs"]
pub(crate) mod batch_gr_preview;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod queued_gr_installed {
    use super::*;
    use crate::Driver;
    const OUTPUT_BYTES: [usize; 6] = [40960, 1280, 1280, 40960, 40960, 10240];
    fn execute_read(
        context: &Context<'_>,
        inputs: &[DeviceBuffer<'_>; 4],
        outputs: &mut [DeviceBuffer<'_>; 6],
        queued: bool,
        epsilon: f32,
    ) -> Result<u32> {
        let [residual, gamma, dw, uw] = inputs;
        let [xn, down, activated, gates, products, mixed] = outputs;
        if queued {
            context.gr_read_chain_queued(
                residual, gamma, dw, uw, epsilon, xn, down, activated, gates, products, mixed,
            )
        } else {
            context.gr_norm_f32(residual, gamma, epsilon, xn)?;
            context.gr_down_projection_bf16_f32(dw, xn, down)?;
            context.gr_down_silu_hc_f32(down, activated)?;
            context.gr_up_projection_bf16_f32(uw, activated, gates)?;
            context.gr_gate_mean_layer_fused_f32(xn, gates, products, mixed)?;
            context.gr_read_finite_mask([xn, down, activated, gates, products])
        }
    }
    fn read_outputs(outputs: &[DeviceBuffer<'_>; 6]) -> Result<Vec<Vec<u8>>> {
        outputs
            .iter()
            .map(|buffer| {
                let mut bytes = vec![0; buffer.bytes];
                buffer.copy_to(&mut bytes)?;
                Ok(bytes)
            })
            .collect()
    }
    fn residual_bytes(pattern: usize) -> Vec<u8> {
        (0..10240usize)
            .flat_map(|i| {
                let x = if pattern == 0 {
                    if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                } else {
                    ((i % 37) as f32 - 18.0) / 32.0
                };
                x.to_le_bytes()
            })
            .collect()
    }
    #[test]
    #[ignore = "Root-only new same-kernel queued GR completion boundary"]
    fn original_first_queued_gr_read_exact_and_status_reset() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_QUEUED_GR").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().expect("installed driver");
        let device = driver.device(0).expect("device");
        let context = device
            .create_context(32 * 1024 * 1024)
            .expect("bounded context");
        let result: Result<(u64, u32)> = (|| {
            let mut inputs = [
                context.allocate(40960)?,
                context.allocate(40960)?,
                context.allocate(6553600)?,
                context.allocate(6553600)?,
            ];
            let mut outputs = [
                context.allocate(40960)?,
                context.allocate(1280)?,
                context.allocate(1280)?,
                context.allocate(40960)?,
                context.allocate(40960)?,
                context.allocate(10240)?,
            ];
            let operation: Result<(u64, u32)> = (|| {
                inputs[1].copy_from(
                    &(0..10240usize)
                        .flat_map(|i| (1.0f32 + (i % 7) as f32 / 16.0).to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
                // Sanitized exact BF16 powers and sign bits, independent of
                // candidate outputs. Original admitted kernels are the oracle.
                for (role, weight) in inputs[2..].iter_mut().enumerate() {
                    let bytes: Vec<_> = (0..3276800usize)
                        .flat_map(|i| {
                            let bits = if (i + role) % 3 == 0 {
                                0x3b00u16
                            } else {
                                0xbb00u16
                            };
                            bits.to_le_bytes()
                        })
                        .collect();
                    weight.copy_from(&bytes)?;
                }
                let mut mismatches = 0u64;
                let mut guards = 0u32;
                let mut reset_expected = None;
                for pattern in 0..2 {
                    inputs[0].copy_from(&residual_bytes(pattern))?;
                    let original_mask = execute_read(&context, &inputs, &mut outputs, false, 1e-6)?;
                    let expected = read_outputs(&outputs)?;
                    let candidate_mask = execute_read(&context, &inputs, &mut outputs, true, 1e-6)?;
                    let actual = read_outputs(&outputs)?;
                    if original_mask != 0 || candidate_mask != original_mask {
                        mismatches += 1;
                    }
                    for (x, y) in expected.iter().zip(&actual) {
                        mismatches += x
                            .chunks_exact(4)
                            .zip(y.chunks_exact(4))
                            .filter(|(a, b)| a != b)
                            .count() as u64;
                    }
                    if pattern == 1 {
                        reset_expected = Some(expected);
                    }
                }
                let before = read_outputs(&outputs)?;
                if execute_read(&context, &inputs, &mut outputs, true, -1.0)
                    != Err(Error::InvalidQwenShape)
                {
                    mismatches += 1;
                }
                if read_outputs(&outputs)? != before {
                    mismatches += 1;
                }
                guards += 1;
                // Full-state late NaN: compare actual original finite mask,
                // then prove dedicated status reset by a valid recovery.
                let mut invalid = residual_bytes(1);
                invalid[40956..].copy_from_slice(&f32::NAN.to_le_bytes());
                inputs[0].copy_from(&invalid)?;
                let old = execute_read(&context, &inputs, &mut outputs, false, 1e-6)?;
                let queued = execute_read(&context, &inputs, &mut outputs, true, 1e-6)?;
                if old == 0 || old != queued {
                    mismatches += 1;
                }
                guards += 1;
                inputs[0].copy_from(&residual_bytes(1))?;
                if execute_read(&context, &inputs, &mut outputs, true, 1e-6)? != 0
                    || read_outputs(&outputs)? != reset_expected.ok_or(Error::InvalidQwenShape)?
                {
                    mismatches += 1;
                }
                guards += 1;
                if outputs.iter().map(|b| b.bytes).ne(OUTPUT_BYTES) {
                    mismatches += 1;
                }
                Ok((mismatches, guards))
            })();
            // Attempt every owned release even after any primary refusal.
            let mut cleanup = Ok(());
            for buffer in outputs.into_iter().chain(inputs) {
                cleanup = combine(cleanup, buffer.release());
            }
            combine(operation, cleanup)
        })();
        let allocated = context.allocated_bytes();
        let result = combine(result, context.close());
        let (mismatches, guards) = result.expect("completed new boundary with exhaustive cleanup");
        assert_eq!(allocated, 0);
        assert_eq!(mismatches, 0);
        assert_eq!(guards, 3);
        eprintln!(
            "QUEUED_GR PASS exact_words=67840 old_first=true all6_outputs=true status_reset=true guards={guards} allocated0=true"
        );
    }
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod gdn_products_installed {
    use super::*;
    use crate::Driver;
    fn encode(values: impl Iterator<Item = f32>) -> Vec<u8> {
        values.flat_map(f32::to_le_bytes).collect()
    }
    fn read_pair(next: &DeviceBuffer<'_>, output: &DeviceBuffer<'_>) -> Result<[Vec<u8>; 2]> {
        let mut state = vec![0; 3145728];
        let mut readout = vec![0; 24576];
        next.copy_to(&mut state)?;
        output.copy_to(&mut readout)?;
        Ok([state, readout])
    }
    fn count_difference(expected: &[Vec<u8>; 2], actual: &[Vec<u8>; 2]) -> u64 {
        expected
            .iter()
            .zip(actual)
            .map(|(x, y)| {
                x.chunks_exact(4)
                    .zip(y.chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count() as u64
            })
            .sum()
    }
    #[test]
    #[ignore = "Root-only new GDN whole-product transport boundary"]
    fn original_first_gdn_full_products_exact_and_whole_owner_guards() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_GDN_PRODUCTS").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().expect("installed driver");
        let device = driver.device(0).expect("device");
        let context = device
            .create_context(24 * 1024 * 1024)
            .expect("bounded context");
        let result: Result<(u64, u32)> = (|| {
            let mut inputs = [
                context.allocate(3145728)?,
                context.allocate(40960)?,
                context.allocate(40960)?,
                context.allocate(192)?,
                context.allocate(192)?,
            ];
            let mut uploaded = [
                context.allocate(8192)?,
                context.allocate(8192)?,
                context.allocate(24576)?,
                context.allocate(192)?,
                context.allocate(192)?,
            ];
            let mut outputs = [
                context.allocate(3145728)?,
                context.allocate(24576)?,
                context.allocate(3145728)?,
                context.allocate(24576)?,
            ];
            let operation: Result<(u64, u32)> = (|| {
                let mut mismatches = 0u64;
                let mut guards = 0u32;
                let mut last_expected = None;
                let mut last_qk = Vec::new();
                let mut last_h = Vec::new();
                for pattern in 0..2usize {
                    let state = encode((0..786432usize).map(|i| {
                        if pattern == 0 {
                            if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                        } else {
                            ((i % 13) as f32 - 6.0) / 1024.0
                        }
                    }));
                    let qk = encode((0..10240usize).map(|i| {
                        if i >= 4096 {
                            17.0f32 + (i % 7) as f32
                        } else if pattern == 0 {
                            if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                        } else {
                            ((i % 11) as f32 - 5.0) / 64.0
                        }
                    }));
                    let h = encode((0..10240usize).map(|i| {
                        if i < 4096 {
                            -23.0f32 - (i % 9) as f32
                        } else if pattern == 0 {
                            if i % 2 == 0 { 0.0f32 } else { -0.0f32 }
                        } else {
                            ((i % 29) as f32 - 14.0) / 32.0
                        }
                    }));
                    let gate = encode((0..48usize).map(|i| -0.0625f32 * (1 + (i % 5)) as f32));
                    let beta = encode((0..48usize).map(|i| 0.125f32 + (i % 7) as f32 / 16.0));
                    inputs[0].copy_from(&state)?;
                    // Independent OLD marshaling FIRST from canonical host
                    // slices, not candidate handles or fitted expected math.
                    uploaded[0].copy_from(&qk[..8192])?;
                    uploaded[1].copy_from(&qk[8192..16384])?;
                    uploaded[2].copy_from(&h[16384..])?;
                    uploaded[3].copy_from(&gate)?;
                    uploaded[4].copy_from(&beta)?;
                    {
                        let [next, output, _, _] = &mut outputs;
                        context.gdn_step_f32(
                            &inputs[0],
                            &uploaded[0],
                            &uploaded[1],
                            &uploaded[2],
                            &uploaded[3],
                            &uploaded[4],
                            next,
                            output,
                        )?;
                    }
                    let expected = read_pair(&outputs[0], &outputs[1])?;
                    if expected.iter().any(|bytes| {
                        bytes.chunks_exact(4).any(|b| {
                            !f32::from_le_bytes(b.try_into().expect("four bytes")).is_finite()
                        })
                    }) {
                        mismatches += 1;
                    }
                    inputs[1].copy_from(&qk)?;
                    inputs[2].copy_from(&h)?;
                    inputs[3].copy_from(&gate)?;
                    inputs[4].copy_from(&beta)?;
                    {
                        let [_, _, next, output] = &mut outputs;
                        context.gdn_step_from_products_f32(
                            &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], next,
                            output,
                        )?;
                    }
                    mismatches +=
                        count_difference(&expected, &read_pair(&outputs[2], &outputs[3])?);
                    last_expected = Some(expected);
                    last_qk = qk;
                    last_h = h;
                }
                // Only unused portions are poisoned. The same original old
                // expected output proves exact fixed subrange association.
                for bytes in last_qk[16384..].chunks_exact_mut(4) {
                    bytes.copy_from_slice(&f32::NAN.to_le_bytes());
                }
                for bytes in last_h[..16384].chunks_exact_mut(4) {
                    bytes.copy_from_slice(&f32::INFINITY.to_le_bytes());
                }
                inputs[1].copy_from(&last_qk)?;
                inputs[2].copy_from(&last_h)?;
                {
                    let [_, _, next, output] = &mut outputs;
                    context.gdn_step_from_products_f32(
                        &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], next, output,
                    )?;
                }
                mismatches += count_difference(
                    &last_expected.ok_or(Error::InvalidQwenShape)?,
                    &read_pair(&outputs[2], &outputs[3])?,
                );
                let before = read_pair(&outputs[2], &outputs[3])?;
                // New whole-owner admission must reject both full shape gaps
                // before writing either next-state or readout candidate.
                let bad = context.allocate(40956)?;
                let shape_operation: Result<()> = (|| {
                    let [_, _, next, output] = &mut outputs;
                    if context.gdn_step_from_products_f32(
                        &inputs[0], &bad, &inputs[2], &inputs[3], &inputs[4], next, output,
                    ) != Err(Error::InvalidQwenShape)
                    {
                        mismatches += 1;
                    }
                    if context.gdn_step_from_products_f32(
                        &inputs[0], &inputs[1], &bad, &inputs[3], &inputs[4], next, output,
                    ) != Err(Error::InvalidQwenShape)
                    {
                        mismatches += 1;
                    }
                    Ok(())
                })();
                combine(shape_operation, bad.release())?;
                guards += 2;
                let foreign_context = device.create_context(1024 * 1024)?;
                let foreign = foreign_context.allocate(40960)?;
                let context_operation: Result<()> = (|| {
                    let [_, _, next, output] = &mut outputs;
                    if context.gdn_step_from_products_f32(
                        &inputs[0], &foreign, &inputs[2], &inputs[3], &inputs[4], next, output,
                    ) != Err(Error::ContextMismatch)
                    {
                        mismatches += 1;
                    }
                    Ok(())
                })();
                let context_operation = combine(context_operation, foreign.release());
                combine(context_operation, foreign_context.close())?;
                guards += 1;
                // Safe public mutable references cannot express state==next.
                // Test the SAME private whole-owner admission with duplicated
                // actual immutable owner refs; no forged buffer or launch.
                let mut whole = Operation::GdnStep.layout();
                whole.bytes = [3145728, 40960, 40960, 192, 192, 3145728, 24576, 0, 0];
                whole.align = [4; 9];
                whole.count = 7;
                whole.outputs = 0b1100000;
                let alias = admission(
                    &context,
                    &[
                        &inputs[0],
                        &inputs[1],
                        &inputs[2],
                        &inputs[3],
                        &inputs[4],
                        &inputs[0],
                        &outputs[3],
                    ],
                    Admission {
                        operation: Operation::GdnStep,
                        layout: Ok(whole),
                        asset: qwen_ffi::asset(Operation::GdnStep),
                        epsilon: 0.0,
                        in_place: false,
                    },
                );
                if !matches!(alias, Err(Error::OutputAliasesInput)) {
                    mismatches += 1;
                }
                guards += 1;
                if read_pair(&outputs[2], &outputs[3])? != before {
                    mismatches += 1;
                }
                Ok((mismatches, guards))
            })();
            let mut cleanup = Ok(());
            for buffer in outputs.into_iter().chain(uploaded).chain(inputs) {
                cleanup = combine(cleanup, buffer.release());
            }
            combine(operation, cleanup)
        })();
        let allocated = context.allocated_bytes();
        let result = combine(result, context.close());
        let (mismatches, guards) = result.expect("completed changed GDN boundary and cleanup");
        assert_eq!(allocated, 0);
        assert_eq!(mismatches, 0);
        assert_eq!(guards, 4);
        eprintln!(
            "GDN_PRODUCTS PASS finite_words=1585152 unused_tail_words=792576 exact_words=2377728 old_first=true next_state_and_readout=true guards={guards} allocated0=true"
        );
    }
}

#[path = "qwen_shared_tail.rs"]
pub(crate) mod qwen_shared_tail;

// Additive closed MTP input prefix; original dispatch stays byte-exact.
#[path = "mtp_input_workspace.rs"]
pub(crate) mod mtp_input_workspace;

// Additive closed GDN row stage queue; original GDN dispatch stays byte-exact.
#[path = "gdn_closed_queue.rs"]
pub(crate) mod gdn_closed_queue;

// Closed batched GDN program of the Strata PREFILL path (option B); needs the
// Root-built PTX images and pins, so it is wired in last (see gdn_native_batch.rs).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gdn_native_batch.rs"]
pub(crate) mod gdn_native_batch;

// Closed batched MoE router + shared-expert program of the Strata PREFILL path; needs the Root-built PTX image and
// pin, so it is wired in last (see moe_prefill_batch.rs).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "moe_prefill_batch.rs"]
pub(crate) mod moe_prefill_batch;

// Closed single-token fused GDN program of the Original Strata engine (default `no_fused_gdn = false`); needs the
// Root-built PTX image and pin, so it is wired in last (see gdn_fused_t1.rs).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gdn_fused_t1.rs"]
pub(crate) mod gdn_fused_t1;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gr_batch_inject_workspace.rs"]
pub(crate) mod gr_batch_inject_workspace;

// Closed original PLE whole-role queue; old entry bodies remain unchanged.
#[path = "ple_closed_queue.rs"]
pub(crate) mod ple_closed_queue;

#[path = "gr_native_batch.rs"]
pub(crate) mod gr_native_batch;
