//! The fixed CUDA route operation: the 512 logits go to the device and the top-10 expert ids and weights come back.
//! Explicit releases are part of success: a cleanup failure withholds the host result. Also maps driver errors to the
//! closed runtime error categories.

use super::{Context, DriverError, EXPERTS, Error, IDS_BYTES, LOGITS_BYTES, Result, SELECTED, Stage, WEIGHTS_BYTES};
use leleka_cuda_driver::DeviceBuffer;

fn logits_to_bytes(values: &[f32; EXPERTS]) -> [u8; LOGITS_BYTES] {
    let mut logits_bytes = [0_u8; LOGITS_BYTES];
    for (chunk, value) in logits_bytes.as_chunks_mut::<{ std::mem::size_of::<f32>() }>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    logits_bytes
}

fn decode_route(
    ids_bytes: &[u8; IDS_BYTES],
    weights_bytes: &[u8; WEIGHTS_BYTES],
) -> ([i32; SELECTED], [f32; SELECTED]) {
    let ids = std::array::from_fn(|index| {
        let start = index * std::mem::size_of::<i32>();
        i32::from_ne_bytes(ids_bytes[start..start + 4].try_into().expect("fixed ID extent"))
    });
    let weights = std::array::from_fn(|index| {
        let start = index * std::mem::size_of::<f32>();
        f32::from_ne_bytes(weights_bytes[start..start + 4].try_into().expect("fixed weight extent"))
    });
    (ids, weights)
}

/// Explicit releases are part of success: a cleanup/restoration failure
/// withholds the host result. On an earlier error, Drop remains best-effort
/// and the poisoned Driver retains uncertain resources as its contract says.
fn release_route_buffers(
    input: DeviceBuffer<'_>,
    ids_buffer: DeviceBuffer<'_>,
    weights_buffer: DeviceBuffer<'_>,
) -> Result<()> {
    weights_buffer.release().map_err(map_driver_error)?;
    ids_buffer.release().map_err(map_driver_error)?;
    input.release().map_err(map_driver_error)
}

pub(super) fn run_cuda(context: &Context<'_>, values: &[f32; EXPERTS]) -> Result<([i32; SELECTED], [f32; SELECTED])> {
    let logits_bytes = logits_to_bytes(values);

    let mut input = context.allocate(LOGITS_BYTES).map_err(map_driver_error)?;
    let mut ids_buffer = context.allocate(IDS_BYTES).map_err(map_driver_error)?;
    let mut weights_buffer = context.allocate(WEIGHTS_BYTES).map_err(map_driver_error)?;

    input.copy_from(&logits_bytes).map_err(map_driver_error)?;
    context.qwen_route_top10(&input, &mut ids_buffer, &mut weights_buffer).map_err(map_driver_error)?;

    let mut ids_bytes = [0_u8; IDS_BYTES];
    let mut weights_bytes = [0_u8; WEIGHTS_BYTES];
    ids_buffer.copy_to(&mut ids_bytes).map_err(map_driver_error)?;
    weights_buffer.copy_to(&mut weights_bytes).map_err(map_driver_error)?;

    release_route_buffers(input, ids_buffer, weights_buffer)?;

    Ok(decode_route(&ids_bytes, &weights_bytes))
}

pub(in super::super) fn map_driver_error(error: DriverError) -> Error {
    match error {
        DriverError::UnsupportedQwenOperation => Error::Unsupported(Stage::MoeRoute),
        DriverError::HostAllocation | DriverError::BudgetExceeded => Error::InputAllocation,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}
