//! Kernel runners of the scalar GDN stages: gates, the recurrence step and the output norm, with their device
//! upload, download and release helpers. Every output is read back and checked finite before use.
//! Also the `prefill_gdn_pool` switch that pools the 3.1 MB state buffers across layers and chunks.
use crate::qwen_forward::gdn::shape_of;

use super::{
    CandidatePair, Context, DeviceBuffer, Error, InputBindingError, POOL_OVERRIDE, RecurrenceOperands, Result, Stage,
    driver_error, GdnShape,
};

/// The device copies one `gates` call owns: alpha and beta always, dt and a only when no resident copy is lent.
struct GateUploads<'a> {
    alpha: DeviceBuffer<'a>,
    beta: DeviceBuffer<'a>,
    dt_owned: Option<DeviceBuffer<'a>>,
    a_owned: Option<DeviceBuffer<'a>>,
}
/// The sigmoid and softplus-gate outputs, still on the device, with their downloaded values.
struct GateOutputs<'a> {
    gate: DeviceBuffer<'a>,
    sigmoid: DeviceBuffer<'a>,
    gate_values: Box<[f32]>,
    sigmoid_values: Box<[f32]>,
}
/// The four host vectors the gate kernels read: the raw alpha and beta of the current token and the layer's dt and a.
#[derive(Clone, Copy)]
pub(super) struct GateHostOperands<'h> {
    pub(super) alpha: &'h [f32],
    pub(super) beta: &'h [f32],
    pub(super) dt: &'h [f32],
    pub(super) a: &'h [f32],
}
pub(super) fn gates(
    context: &Context<'_>,
    host: GateHostOperands<'_>,
    resident: Option<[&DeviceBuffer<'_>; 2]>,
) -> Result<CandidatePair> {
    let GateUploads { alpha, beta, dt_owned, a_owned } = upload_gate_inputs(context, host, resident)?;
    let dt = resident.map(|v| v[0]).or(dt_owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let a = resident.map(|v| v[1]).or(a_owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let GateOutputs { gate, sigmoid, gate_values, sigmoid_values } = run_gate_kernels(context, &alpha, &beta, dt, a)?;
    release([alpha, beta, gate, sigmoid])?;
    release_owned(dt_owned)?;
    release_owned(a_owned)?;
    Ok((gate_values, sigmoid_values))
}
fn upload_gate_inputs<'a>(
    context: &'a Context<'_>,
    host: GateHostOperands<'_>,
    resident: Option<[&DeviceBuffer<'_>; 2]>,
) -> Result<GateUploads<'a>> {
    for values in [host.alpha, host.beta, host.dt, host.a] {
        validate_values(values, shape_of(context).heads)?;
    }
    let alpha = upload(context, host.alpha)?;
    let beta = upload(context, host.beta)?;
    let dt_owned = if resident.is_none() { Some(upload(context, host.dt)?) } else { None };
    let a_owned = if resident.is_none() { Some(upload(context, host.a)?) } else { None };
    Ok(GateUploads { alpha, beta, dt_owned, a_owned })
}
fn run_gate_kernels<'a>(
    context: &'a Context<'_>,
    alpha: &DeviceBuffer<'_>,
    beta: &DeviceBuffer<'_>,
    dt: &DeviceBuffer<'_>,
    a: &DeviceBuffer<'_>,
) -> Result<GateOutputs<'a>> {
    let heads = shape_of(context).heads;
    let mut gate = allocate(context, heads)?;
    let mut sigmoid = allocate(context, heads)?;
    context.gdn_beta_sigmoid_f32(beta, &mut sigmoid).map_err(driver_error)?;
    let sigmoid_values = download(&sigmoid, heads)?;
    context.gdn_gate_softplus_f32(alpha, dt, a, &mut gate).map_err(driver_error)?;
    let gate_values = download(&gate, heads)?;
    Ok(GateOutputs { gate, sigmoid, gate_values, sigmoid_values })
}
fn release_owned(buffer: Option<DeviceBuffer<'_>>) -> Result<()> {
    if let Some(v) = buffer {
        v.release().map_err(driver_error)?;
    }
    Ok(())
}
/// The host-side operands of one recurrence step.
struct RecurHost<'h> {
    state: &'h [f32],
    q: &'h [f32],
    k: &'h [f32],
    v: &'h [f32],
    gate: &'h [f32],
    beta: &'h [f32],
}
impl RecurHost<'_> {
    fn validate(&self, shape: GdnShape) -> Result<()> {
        let operands = [
            (self.state, shape.state),
            (self.q, shape.qk),
            (self.k, shape.qk),
            (self.v, shape.values),
            (self.gate, shape.heads),
            (self.beta, shape.heads),
        ];
        for (values, count) in operands {
            validate_values(values, count)?;
        }
        Ok(())
    }
    fn upload_all<'a>(&self, context: &'a Context<'_>) -> Result<[DeviceBuffer<'a>; 6]> {
        let state = upload(context, self.state)?;
        let q = upload(context, self.q)?;
        let k = upload(context, self.k)?;
        let v = upload(context, self.v)?;
        let gate = upload(context, self.gate)?;
        let beta = upload(context, self.beta)?;
        Ok([state, q, k, v, gate, beta])
    }
}
// Source-defined immutable state and the five operands of one recurrence step.
pub(super) fn recur(context: &Context<'_>, state: &[f32], operands: RecurrenceOperands<'_>) -> Result<CandidatePair> {
    let RecurrenceOperands { q, k, v, gate, beta } = operands;
    let host = RecurHost { state, q, k, v, gate, beta };
    let shape = shape_of(context);
    host.validate(shape)?;
    let [state, q, k, v, gate, beta] = host.upload_all(context)?;
    let mut next = allocate(context, shape.state)?;
    let mut output = allocate(context, shape.values)?;
    let (qkv, gates) =
        (leleka_cuda_driver::GdnQkv { q: &q, k: &k, v: &v }, leleka_cuda_driver::GdnGates { gate: &gate, beta: &beta });
    let result = leleka_cuda_driver::GdnStepResult { next_state: &mut next, output: &mut output };
    context.gdn_step_f32(&state, qkv, gates, result).map_err(driver_error)?;
    let next_values = download(&next, shape.state)?;
    let output_values = download(&output, shape.values)?;
    release([state, q, k, v, gate, beta, next, output])?;
    Ok((next_values, output_values))
}
/// The learned scale of the GDN output norm for one call: its host values, the resident device copy when one is lent,
/// and the norm epsilon.
#[derive(Clone, Copy)]
pub(super) struct OutNormScale<'a, 'ctx> {
    pub(super) gamma: &'a [f32],
    pub(super) resident: Option<&'a DeviceBuffer<'ctx>>,
    pub(super) epsilon: f32,
}
pub(super) fn out_norm(
    context: &Context<'_>,
    input: &[f32],
    z: &[f32],
    scale: OutNormScale<'_, '_>,
) -> Result<Box<[f32]>> {
    let OutNormScale { gamma, resident, epsilon } = scale;
    let (input, z) = upload_out_norm_inputs(context, input, z, gamma)?;
    let owned = upload_unless_resident(context, resident, gamma)?;
    let gamma = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let mut output = allocate(context, shape_of(context).values)?;
    let readout = leleka_cuda_driver::GdnOutNormInput { readout: &input, z: &z };
    context.gdn_out_norm_f32(readout, gamma, &mut output, epsilon).map_err(driver_error)?;
    let values = download(&output, shape_of(context).values)?;
    release_with_owned([input, z, output], owned)?;
    Ok(values)
}
/// Uploads `values` only when no resident device copy is supplied.
pub(super) fn upload_unless_resident<'a>(
    context: &'a Context<'_>,
    resident: Option<&DeviceBuffer<'_>>,
    values: &[f32],
) -> Result<Option<DeviceBuffer<'a>>> {
    if resident.is_none() { Ok(Some(upload(context, values)?)) } else { Ok(None) }
}
/// Releases the operand buffers, then the optionally uploaded constant.
pub(super) fn release_with_owned<const N: usize>(
    buffers: [DeviceBuffer<'_>; N],
    owned: Option<DeviceBuffer<'_>>,
) -> Result<()> {
    release(buffers)?;
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(())
}
fn upload_out_norm_inputs<'a>(
    context: &'a Context<'_>,
    input: &[f32],
    z: &[f32],
    gamma: &[f32],
) -> Result<(DeviceBuffer<'a>, DeviceBuffer<'a>)> {
    let shape = shape_of(context);
    validate_values(input, shape.values)?;
    validate_values(z, shape.values)?;
    validate_values(gamma, shape.head)?;
    let input = upload(context, input)?;
    let z = upload(context, z)?;
    Ok((input, z))
}
pub(super) fn allocate<'a>(context: &'a Context<'_>, count: usize) -> Result<DeviceBuffer<'a>> {
    context.allocate(count.checked_mul(4).ok_or(Error::Overflow)?).map_err(driver_error)
}
pub(super) fn upload<'a>(context: &'a Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'a>> {
    validate_values(values, values.len())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    bytes.resize(values.len() * 4, 0);
    for (word, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *word = value.to_le_bytes();
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from_owned(bytes).map_err(driver_error)?;
    Ok(buffer)
}
/// `LELEKA_PREFILL_GDN_POOL` (on by default, `0` restores the allocation per layer): pooled 3.1 MB state buffers
/// across GDN layers and chunks instead of an allocation and a free per layer, and one finite scan of the downloaded
/// state instead of two. Same values, same refusals.
pub(in super::super) fn pool_enabled(settings: &crate::settings::Settings) -> bool {
    match POOL_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    settings.kv.prefill_gdn_pool
}
/// Per-arm override of the pool switch for the replay harness: 1 on, 0 off, -1 follow the environment.
pub(crate) fn set_pool_override(value: i8) {
    POOL_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
pub(super) fn download_unchecked(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let size = count.checked_mul(4).ok_or(Error::Overflow)?;
    let bytes = buffer.copy_to_owned(size).map_err(driver_error)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)));
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    Ok(values.into_boxed_slice())
}
pub(super) fn download(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let size = count.checked_mul(4).ok_or(Error::Overflow)?;
    let bytes = buffer.copy_to_owned(size).map_err(driver_error)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)));
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
pub(super) fn release<const N: usize>(buffers: [DeviceBuffer<'_>; N]) -> Result<()> {
    let mut failure = None;
    for buffer in buffers {
        if let Err(error) = buffer.release() {
            failure.get_or_insert(driver_error(error));
        }
    }
    failure.map_or(Ok(()), Err)
}
pub(super) fn zeros(count: usize) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.resize(count, 0.0);
    Ok(values.into_boxed_slice())
}
pub(super) fn validate_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if !all_finite(values) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
/// `values.iter().all(|v| v.is_finite())`, branch-free inside a block so the loop vectorises (the short-circuiting
/// form scanned the 786,432-float recurrent state of every layer at about one float per cycle).
pub(super) fn all_finite(values: &[f32]) -> bool {
    for block in values.chunks(8192) {
        let mut bad = 0u32;
        for v in block {
            bad |= u32::from((v.to_bits() & 0x7f80_0000) == 0x7f80_0000);
        }
        if bad != 0 {
            return false;
        }
    }
    true
}
pub(super) fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Gdn),
        _ => Error::InvalidDimension,
    }
}
