//! Fixtures and the original-path oracle of the routed resident queue GPU proof: uploads, deterministic weights and
//! activations, the original per-stage products with their refusal, and the comparison of the queue's completion.

use super::{
    Context, DeviceBuffer, DownColumns, Error, QueueProof, Report, Result, RoutedFormat, RoutedGateUpQ8,
    RoutedResidentCompletion, RoutedResidentOutputs, RoutedResidentRefusal, RoutedResidentWeights, combine,
};

pub(super) fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(e) => combine(Err(e), buffer.release()),
    }
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
}
pub(super) fn weights(format: RoutedFormat) -> Vec<u8> {
    let (rows, blocks, width) = match format {
        RoutedFormat::IQ3_XXS => (640, 10, 98),
        RoutedFormat::IQ2_S => (640, 10, 82),
        RoutedFormat::IQ3_S => (640, 10, 110),
        RoutedFormat::IQ4_XS => (640, 10, 136),
        RoutedFormat::IQ4_NL => (2560, 20, 18),
        RoutedFormat::Q2_0 => (2560, 10, 18),
    };
    let mut raw = vec![0; rows * blocks * width];
    for (row, bytes) in raw.chunks_exact_mut(blocks * width).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(width).enumerate() {
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + i * 37 + 11) & 255) as u8;
            }
            // Keep ordinary composed SwiGLU sums representable by native Q8_1
            // HALF headers. Large finite/NaN refusal cases overwrite this below.
            let scale = if matches!(format, RoutedFormat::IQ4_NL | RoutedFormat::Q2_0) { 0x1400u16 } else { 0x0010u16 };
            bytes[..2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    raw
}
pub(super) fn activation(column: usize, changed: bool) -> Vec<u8> {
    (0usize..2560)
        .flat_map(|i| {
            let x = if column.is_multiple_of(7) {
                f32::from_bits(if i.is_multiple_of(2) { 0x8000_0000 } else { 0 })
            } else {
                ((i * 13 + column * 7 + usize::from(changed) * 19) % 43) as f32 / 16.0 - 1.25
            };
            x.to_le_bytes()
        })
        .collect()
}
pub(super) fn view<'a, 'ctx>(
    matrices: &'a [DeviceBuffer<'ctx>; 3],
    gu: RoutedFormat,
    d: RoutedFormat,
) -> RoutedResidentWeights<'a, 'ctx> {
    RoutedResidentWeights {
        gate: &matrices[0],
        up: &matrices[1],
        down: &matrices[2],
        gu_formats: [gu; 2],
        down_format: d,
    }
}
pub(super) fn finite(bytes: &[u8]) -> bool {
    bytes.as_chunks::<4>().0.iter().all(|v| f32::from_le_bytes(*v).is_finite())
}
/// The refusal of a stage, when its product is not finite.
type Refusal = Option<RoutedResidentRefusal>;
/// Read a product back and keep it; a nonfinite one is the refusal `refusal`.
fn keep(products: &mut Vec<Vec<u8>>, buffer: &DeviceBuffer<'_>, refusal: RoutedResidentRefusal) -> Result<Refusal> {
    products.push(read(buffer)?);
    Ok((!finite(&products[products.len() - 1])).then_some(refusal))
}
/// The gate and up products of the original path, stopping at the first nonfinite one.
fn gate_up_products(
    context: &Context<'_>,
    weights: &RoutedResidentWeights<'_, '_>,
    columns: &[&RoutedGateUpQ8<'_>],
    (gate, up): (&mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    products: &mut Vec<Vec<u8>>,
) -> Result<Refusal> {
    context.project_routed_gate_up_columns(weights.gate, columns, gate, weights.gu_formats[0])?;
    let stop = keep(products, gate, RoutedResidentRefusal::Gate)?;
    if stop.is_some() {
        return Ok(stop);
    }
    context.project_routed_gate_up_columns(weights.up, columns, up, weights.gu_formats[1])?;
    keep(products, up, RoutedResidentRefusal::Up)
}
/// The hidden and down products of the original path, stopping at the first refusal.
fn hidden_down_products(
    context: &Context<'_>,
    weights: &RoutedResidentWeights<'_, '_>,
    columns: &[&RoutedGateUpQ8<'_>],
    (gate, up, hidden, down): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    products: &mut Vec<Vec<u8>>,
) -> Result<Refusal> {
    context.moe_swiglu_columns(gate, up, hidden, columns.len())?;
    let stop = keep(products, hidden, RoutedResidentRefusal::Hidden)?;
    if stop.is_some() {
        return Ok(stop);
    }
    let down_columns = DownColumns { total: columns.len(), format: weights.down_format };
    match context.project_routed_down_columns(weights.down, hidden, down, down_columns) {
        Ok(()) => {}
        Err(Error::InvalidQ8Activation) => {
            return Ok(Some(RoutedResidentRefusal::DownQuant));
        }
        Err(e) => return Err(e),
    }
    keep(products, down, RoutedResidentRefusal::Down)
}
pub(super) fn original(
    context: &Context<'_>,
    weights: RoutedResidentWeights<'_, '_>,
    columns: &[&RoutedGateUpQ8<'_>],
    buffers: &mut [DeviceBuffer<'_>; 4],
) -> Result<(Option<RoutedResidentRefusal>, Vec<Vec<u8>>)> {
    let [gate, up, hidden, down] = &mut *buffers;
    let mut products = Vec::new();
    let stop = gate_up_products(context, &weights, columns, (&mut *gate, &mut *up), &mut products)?;
    if stop.is_some() {
        return Ok((stop, products));
    }
    let refusal = hidden_down_products(context, &weights, columns, (&*gate, &*up, hidden, down), &mut products)?;
    Ok((refusal, products))
}
pub(super) fn compare(original: &[u8], actual: &[u8], report: &mut Report) {
    report.products += 1;
    report.errors += usize::from(original.len() != actual.len());
    for (a, b) in original.as_chunks::<4>().0.iter().zip(actual.as_chunks::<4>().0) {
        report.words += 1;
        report.differences += usize::from(a != b);
    }
}
/// The queue against the original path over the columns: same products, same refusal.
pub(super) fn pair(
    proof: &mut QueueProof<'_, '_, '_, '_, '_>,
    weights: RoutedResidentWeights<'_, '_>,
    columns: &[&RoutedGateUpQ8<'_>],
    buffers: &mut [DeviceBuffer<'_>; 4],
) -> Result<Option<RoutedResidentRefusal>> {
    let QueueProof { context, queue, report } = proof;
    let (gu, d) = (weights.gu_formats[0], weights.down_format);
    // Baseline FIRST; no expected tensors generated by the queue.
    let (expected, products) = original(context, weights, columns, buffers)?;
    let [gate, up, hidden, down] = &mut *buffers;
    let completion = queue.compose(weights, columns, RoutedResidentOutputs { gate, up, hidden, down })?;
    let actual = completion.numerical_refusal();
    if expected.is_some() || actual != expected {
        eprintln!("routed queue gu={gu:?} down={d:?} T={} original={expected:?} queued={actual:?}", columns.len());
    }
    witness_completion(&completion, expected, actual, report);
    // Original finite-prefix products are meaningful even on refusal; later
    // speculative products are neither expected nor published.
    drop(completion);
    for (product, actual) in products.iter().zip(buffers.iter()) {
        compare(product, &read(actual)?, report);
    }
    Ok(actual)
}
/// The completion publishes the down product exactly when the original did not refuse, and the hidden product
/// when it got that far.
fn witness_completion(
    completion: &RoutedResidentCompletion<'_, '_, '_>,
    expected: Option<RoutedResidentRefusal>,
    actual: Option<RoutedResidentRefusal>,
    report: &mut Report,
) {
    report.errors += usize::from(actual != expected);
    report.errors += usize::from(completion.completed_down().is_some() != expected.is_none());
    report.errors += usize::from(
        completion.completed_hidden().is_some()
            != matches!(expected, None | Some(RoutedResidentRefusal::DownQuant | RoutedResidentRefusal::Down)),
    );
}
