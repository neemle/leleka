//! Moved out of the parent module by STRA-338: fn admission, fn owned_mtp_scratch.

#[allow(unused_imports)]
use super::*;

pub(super) fn admission<'asset>(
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
pub(super) fn owned_mtp_scratch<'a, 'd>(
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
