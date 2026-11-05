//! Moved out of the parent module by STRA-338: fn prepare_gr_read_set, fn unload, fn ranges, fn ranges_layout, fn native_span.

#[allow(unused_imports)]
use super::*;

/// Resolve the fixed layer-read set privately. Existing independent slots are
/// retained; no newly loaded member is published until all six entries resolve
/// and the previous context is restored. There is no caller-selected operation.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(super) fn prepare_gr_read_set(context: &Context<'_>, assets: [&Asset; 5]) -> Result<[FixedKernel; 6]> {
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

pub(super) fn unload<B: Backend>(backend: &B, cache: &Cache) -> Result<()> {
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
pub(super) fn ranges(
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
pub(super) fn ranges_layout(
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
pub(super) fn native_span(bytes: usize) -> Result<()> {
    // Bound the greatest byte offset, not merely each dimension separately.
    // Current GR v1 arrays are smaller; future signed-address PTX cannot
    // silently inherit a weaker product-only admission rule.
    if bytes == 0 || bytes - 1 > i32::MAX as usize {
        Err(Error::InvalidQwenShape)
    } else {
        Ok(())
    }
}
