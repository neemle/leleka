//! Methods of `Report`: `guard`, `compare`.
//! Functions: `valid_product`, `float_bytes`, `close_all`, `finish` and 12 more.

use super::{
    Bf16ProjectionShape, Context, DeviceBuffer, Error, MATRIX_BYTES, Report, Result, RouterBuffers, map_driver_error,
    validate_activation, validate_logits,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{AssertUnwindSafe, BindingIdentity, Cell, Driver, GrRole, Rc, RefMut, ResidualReady, TokenLayer, report};

impl Report {
    pub(super) fn guard(&mut self, passed: bool) {
        self.guards += 1;
        self.failed_guards += usize::from(!passed);
    }
    pub(super) fn compare(
        &mut self,
        expected: &([f32; 512], [i32; 10], [f32; 10]),
        actual: &([f32; 512], [i32; 10], [f32; 10]),
    ) {
        self.guard(valid_product(expected));
        self.guard(valid_product(actual));
        self.cases += 1;
        self.logits_words += 512;
        self.ids += 10;
        self.weight_words += 10;
        self.differences += expected.0.iter().zip(actual.0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        self.differences += expected.1.iter().zip(actual.1).filter(|(a, b)| **a != *b).count();
        self.differences += expected.2.iter().zip(actual.2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
}

pub(super) fn valid_product(product: &([f32; 512], [i32; 10], [f32; 10])) -> bool {
    if product.0.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut seen = [false; 512];
    for (rank, (&id, &weight)) in product.1.iter().zip(&product.2).enumerate() {
        if !(0..512).contains(&id) || !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return false;
        }
        let slot = id as usize;
        if seen[slot] || (rank > 0 && weight > product.2[rank - 1]) {
            return false;
        }
        seen[slot] = true;
    }
    true
}

pub(super) fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn close_all(buffers: &mut [Option<DeviceBuffer<'_>>]) -> Result<()> {
    let mut primary = None;
    for buffer in buffers.iter_mut().rev().filter_map(Option::take) {
        if let Err(error) = buffer.release() {
            primary.get_or_insert(map_driver_error(error));
        }
    }
    primary.map_or(Ok(()), Err)
}
pub(super) fn finish<T>(operation: Result<T>, cleanup: Result<()>) -> Result<T> {
    match operation {
        Err(primary) => Err(primary),
        Ok(value) => cleanup.map(|()| value),
    }
}

// Original cached-matrix numerical path, independent per-call transport owners.
// SAME original bf16_f32, full512 D2H, releases, finite validation before routing.
pub(super) fn original_project(context: &Context<'_>, matrix: &DeviceBuffer<'_>, values: &[f32]) -> Result<[f32; 512]> {
    validate_activation(values)?;
    if matrix.len() != MATRIX_BYTES {
        return Err(Error::InvalidDimension);
    }
    let mut buffers: [Option<DeviceBuffer<'_>>; 2] = std::array::from_fn(|_| None);
    let operation = project_buffers(context, matrix, values, &mut buffers);
    let cleanup = close_all(&mut buffers);
    let values = finish(operation, cleanup)?;
    validate_logits(&values)?;
    Ok(values)
}
/// The device sequence of `original_project`; the buffers it allocates stay in `buffers` for the caller to release.
fn project_buffers<'a>(
    context: &'a Context<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
    buffers: &mut [Option<DeviceBuffer<'a>>; 2],
) -> Result<[f32; 512]> {
    buffers[0] = Some(context.allocate(10240).map_err(map_driver_error)?);
    buffers[1] = Some(context.allocate(2048).map_err(map_driver_error)?);
    let [input, output] = buffers;
    let input = input.as_mut().ok_or(Error::IdentityMismatch)?;
    let output = output.as_mut().ok_or(Error::IdentityMismatch)?;
    input.copy_from(&float_bytes(values)).map_err(map_driver_error)?;
    context
        .bf16_f32(matrix, input, output, Bf16ProjectionShape { rows: 512, columns: 2560 })
        .map_err(map_driver_error)?;
    let mut bytes = [0u8; 2048];
    output.copy_to(&mut bytes).map_err(map_driver_error)?;
    Ok(std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("whole router word"))))
}

// Original run_cuda transport sequence, called only after full host finite check.
pub(super) fn original_route(context: &Context<'_>, values: &[f32; 512]) -> Result<([i32; 10], [f32; 10])> {
    validate_logits(values)?;
    let mut buffers: [Option<DeviceBuffer<'_>>; 3] = std::array::from_fn(|_| None);
    let operation = route_buffers(context, values, &mut buffers);
    let cleanup = close_all(&mut buffers);
    finish(operation, cleanup)
}
fn alloc_route<'a>(context: &'a Context<'_>, buffers: &mut [Option<DeviceBuffer<'a>>; 3]) -> Result<()> {
    buffers[0] = Some(context.allocate(2048).map_err(map_driver_error)?);
    buffers[1] = Some(context.allocate(40).map_err(map_driver_error)?);
    buffers[2] = Some(context.allocate(40).map_err(map_driver_error)?);
    Ok(())
}
/// The device sequence of `original_route`; the buffers it allocates stay in `buffers` for the caller to release.
fn route_buffers<'a>(
    context: &'a Context<'_>,
    values: &[f32; 512],
    buffers: &mut [Option<DeviceBuffer<'a>>; 3],
) -> Result<([i32; 10], [f32; 10])> {
    alloc_route(context, buffers)?;
    let [input, ids, weights] = buffers;
    let input = input.as_mut().ok_or(Error::IdentityMismatch)?;
    let ids = ids.as_mut().ok_or(Error::IdentityMismatch)?;
    let weights = weights.as_mut().ok_or(Error::IdentityMismatch)?;
    input.copy_from(&values.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>()).map_err(map_driver_error)?;
    context.qwen_route_top10(input, ids, weights).map_err(map_driver_error)?;
    read_route(ids, weights)
}
fn read_route(ids: &DeviceBuffer<'_>, weights: &DeviceBuffer<'_>) -> Result<([i32; 10], [f32; 10])> {
    let mut id_bytes = [0u8; 40];
    let mut weight_bytes = [0u8; 40];
    ids.copy_to(&mut id_bytes).map_err(map_driver_error)?;
    weights.copy_to(&mut weight_bytes).map_err(map_driver_error)?;
    Ok((
        std::array::from_fn(|i| i32::from_ne_bytes(id_bytes[i * 4..i * 4 + 4].try_into().expect("whole ID"))),
        std::array::from_fn(|i| f32::from_ne_bytes(weight_bytes[i * 4..i * 4 + 4].try_into().expect("whole weight"))),
    ))
}
pub(super) fn original(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
) -> Result<([f32; 512], [i32; 10], [f32; 10])> {
    let logits = original_project(context, matrix, values)?;
    let (ids, weights) = original_route(context, &logits)?;
    Ok((logits, ids, weights))
}
pub(super) fn candidate(
    workspace: &mut RouterBuffers<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
) -> Result<([f32; 512], [i32; 10], [f32; 10])> {
    let logits = workspace.project(matrix, values)?;
    let (ids, weights) = workspace.route(&logits)?;
    Ok((logits, ids, weights))
}
pub(super) fn snapshot(workspace: &RouterBuffers<'_>) -> Result<Vec<Vec<u8>>> {
    workspace
        .slots
        .iter()
        .map(|slot| {
            let buffer = slot.as_ref().ok_or(Error::IdentityMismatch)?;
            let mut bytes = vec![0; buffer.len()];
            buffer.copy_to(&mut bytes).map_err(map_driver_error)?;
            Ok(bytes)
        })
        .collect()
}
pub(super) fn matrix_bytes() -> Vec<u8> {
    (0..512)
        .flat_map(|row| {
            (0..2560).flat_map(move |column| {
                let value = (((row % 17 * 13 + column * 7) % 31) as f32 - 15.0) / 128.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}
pub(super) fn activation(arm: usize) -> Vec<f32> {
    (0usize..2560)
        .map(|i| match arm {
            0 => (((i * 37 + 11) % 257) as f32 - 128.0) / 64.0,
            1 => {
                if i.is_multiple_of(2) {
                    0.0
                } else {
                    -0.0
                }
            }
            2 => 0.0,
            _ => (((i * 19 + 3) % 251) as f32 - 125.0) / 32.0,
        })
        .collect()
}
pub(super) fn healthy(workspace: &RouterBuffers<'_>, context: &Context<'_>, report: &mut Report) {
    report.guard(!workspace.failed.get() && !context.is_poisoned());
}
