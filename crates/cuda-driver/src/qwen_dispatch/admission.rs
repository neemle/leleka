//! Request admission of the Qwen closed-kernel dispatch: checks that every operand belongs to the context and is live,
//! validates operand count, epsilon and layout against the sealed asset, and allocates the owned MTP scratch buffers.

use super::{
    Admission, Asset, Backend, Context, DeviceBuffer, Error, Operation, Result, combine, ffi, qwen_ffi, ranges_layout,
};

pub(super) fn admission<'asset>(
    context: &Context<'_>,
    buffers: &[&DeviceBuffer<'_>],
    request: Admission<'asset>,
) -> Result<(&'asset Asset, qwen_ffi::Layout, [ffi::BufferHandle; 9])> {
    if context.poisoned() {
        return Err(Error::ContextPoisoned);
    }
    check_owned(context, buffers)?;
    let Admission { operation, layout, asset, epsilon, in_place } = request;
    let (asset, layout) = admitted_layout(buffers.len(), (operation, asset, layout), epsilon)?;
    let (handles, bytes) = buffer_handles(buffers)?;
    ranges_layout(operation, layout, handles, bytes, in_place)?;
    // v1 performs no device allocations: retained failed-free charges still
    // count, and any future scratch/status requires a new checked descriptor.
    if context.allocated.get() > context.budget {
        return Err(Error::BudgetExceeded);
    }
    Ok((asset, layout, handles))
}
/// Every buffer belongs to `context` and is live.
fn check_owned(context: &Context<'_>, buffers: &[&DeviceBuffer<'_>]) -> Result<()> {
    for buffer in buffers {
        if !std::ptr::eq(context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
    }
    Ok(())
}
/// The sealed asset and the layout of a request, once the operand count and the epsilon fit.
fn admitted_layout<'asset>(
    count: usize,
    (operation, asset, layout): (Operation, Option<&'asset Asset>, Result<qwen_ffi::Layout>),
    epsilon: f32,
) -> Result<(&'asset Asset, qwen_ffi::Layout)> {
    let asset = asset.ok_or(Error::UnsupportedQwenOperation)?;
    asset.validate(operation)?;
    let layout = layout?;
    if count != layout.count || (operation.has_epsilon() && (!epsilon.is_finite() || epsilon < 0.0)) {
        return Err(Error::InvalidQwenShape);
    }
    Ok((asset, layout))
}
/// The handles and byte sizes of the operands, the unused tail filled with the first handle.
fn buffer_handles(buffers: &[&DeviceBuffer<'_>]) -> Result<([ffi::BufferHandle; 9], [usize; 9])> {
    let first = buffers[0].handle.ok_or(Error::ContextPoisoned)?;
    let mut handles = [first; 9];
    let mut bytes = [0; 9];
    for (i, buffer) in buffers.iter().enumerate() {
        handles[i] = buffer.handle.ok_or(Error::ContextPoisoned)?;
        bytes[i] = buffer.bytes;
    }
    Ok((handles, bytes))
}
pub(super) fn owned_mtp_scratch<'a, 'd>(context: &'a Context<'d>, sizes: [usize; 4]) -> Result<[DeviceBuffer<'a>; 4]> {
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
