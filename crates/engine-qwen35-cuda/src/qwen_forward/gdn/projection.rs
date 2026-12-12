//! Scalar projection stages of the GDN layer: QKV, alpha, beta, Z and Out matrix products, the convolution and the
//! q/k normalisation, each with a host readback checked finite. Uses the resident dense-weight cache and the input
//! lease when present, otherwise uploads the matrix block for this call only.
use crate::qwen_forward::gdn::shape_of;

use super::gates::{release_with_owned, upload_unless_resident};
use super::{
    Bf16ProjectionShape, CandidatePair, Context, DenseFormat, DenseWeightCache, DeviceBuffer, DriverError, Error,
    GdnInputLease, GdnMatrixKind, GdnMatrixLayout, GdnMatrixRole, GdnWeights, LeaseClaim, ModelBinding, ProjectionKind,
    ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, Result, allocate, binding_error, download, driver_error,
    release, upload, validate_values, zeros, GdnShape,
};

pub(super) fn project(
    context: &Context<'_>,
    operands: ProjectionOperands<'_, '_>,
    source: Option<&GdnInputLease<'_, '_, '_>>,
) -> Result<Box<[f32]>> {
    let (c, _) = operands.weights.shape(operands.role);
    validate_values(operands.activation, c)?;
    if let Some(source) = source {
        return project_leased(context, &operands, source);
    }
    project_uploaded(context, &operands)
}
/// What one GDN projection reads besides the context and the optional input lease.
pub(super) struct ProjectionOperands<'a, 'c> {
    pub(super) binding: &'a ModelBinding,
    pub(super) weights: &'a GdnWeights,
    pub(super) role: GdnMatrixRole,
    pub(super) activation: &'a [f32],
    pub(super) cache: Option<&'a DenseWeightCache<'c>>,
}
impl<'a> ProjectionOperands<'a, '_> {
    /// The operands of a projection that uploads its own matrix block because no resident cache is present.
    pub(super) fn without_cache(
        binding: &'a ModelBinding,
        weights: &'a GdnWeights,
        role: GdnMatrixRole,
        activation: &'a [f32],
    ) -> Self {
        Self { binding, weights, role, activation, cache: None }
    }
}
fn project_leased(
    context: &Context<'_>,
    operands: &ProjectionOperands<'_, '_>,
    source: &GdnInputLease<'_, '_, '_>,
) -> Result<Box<[f32]>> {
    let ProjectionOperands { binding, weights, role, activation, cache } = *operands;
    let (c, r) = weights.shape(role);
    let claim = LeaseClaim { binding: &binding.identity(), context, layer: weights.layer(), source: activation };
    source.buffer(&claim, role)?;
    let cache = cache.ok_or(Error::IdentityMismatch)?;
    let entry = cache.gdn(binding, weights.layer())?;
    if !std::ptr::eq(entry.weights.as_ref(), weights) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.gdn_matrix(entry, role)?;
    project_retained(context, matrix, GdnMatrixLayout { kind, columns: c, rows: r }, source)
}
fn project_uploaded(context: &Context<'_>, operands: &ProjectionOperands<'_, '_>) -> Result<Box<[f32]>> {
    let ProjectionOperands { binding, weights, role, activation, cache } = *operands;
    let (c, r) = weights.shape(role);
    let a = upload(context, activation)?;
    let mut owned = None;
    let (matrix, kind) = if let Some(cache) = cache {
        let entry = cache.gdn(binding, weights.layer())?;
        cache.gdn_matrix(entry, role)?
    } else {
        let (buffer, kind) = upload_matrix_block(context, binding, weights, (role, r))?;
        owned = Some(buffer);
        (owned.as_ref().ok_or(Error::IdentityMismatch)?, kind)
    };
    let mut output = allocate(context, r)?;
    dispatch_projection(context, matrix, &a, &mut output, GdnMatrixLayout { kind, columns: c, rows: r })
        .map_err(driver_error)?;
    release_projection(output, owned, a, r)
}
fn upload_matrix_block<'a>(
    context: &'a Context<'_>,
    binding: &ModelBinding,
    weights: &GdnWeights,
    (role, rows): (GdnMatrixRole, usize),
) -> Result<(DeviceBuffer<'a>, GdnMatrixKind)> {
    let block = binding.gdn_matrix_block(weights, role, 0, rows).map_err(binding_error)?;
    let mut buffer = context.allocate(block.bytes().len()).map_err(driver_error)?;
    buffer.copy_from(block.bytes()).map_err(driver_error)?;
    Ok((buffer, block.kind()))
}
fn release_projection(
    output: DeviceBuffer<'_>,
    owned: Option<DeviceBuffer<'_>>,
    a: DeviceBuffer<'_>,
    rows: usize,
) -> Result<Box<[f32]>> {
    let values = download(&output, rows)?;
    output.release().map_err(driver_error)?;
    if let Some(buffer) = owned {
        buffer.release().map_err(driver_error)?;
    }
    a.release().map_err(driver_error)?;
    validate_values(&values, rows)?;
    Ok(values)
}

pub(super) fn dispatch_projection(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    a: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    layout: GdnMatrixLayout,
) -> std::result::Result<(), DriverError> {
    let GdnMatrixLayout { kind, columns: c, rows: r } = layout;
    match kind {
        GdnMatrixKind::Bf16 => context.bf16_f32(matrix, a, output, Bf16ProjectionShape { rows: r, columns: c }),
        GdnMatrixKind::Q5K => context.q5_k_q8_1(matrix, a, output, Q5KProjectionShape { rows: r, columns: c }),
        GdnMatrixKind::Q6K => context.q6_k_q8_1(matrix, a, output, Q6KProjectionShape { rows: r, columns: c }),
        kind => context.project_q8_1(
            matrix,
            a,
            output,
            ProjectionSpec { rows: r, columns: c, kind: ProjectionKind::Dense(dense_format(kind)?) },
        ),
    }
}

fn dense_format(kind: GdnMatrixKind) -> std::result::Result<DenseFormat, DriverError> {
    match kind {
        GdnMatrixKind::Q8_0 => Ok(DenseFormat::Q8_0),
        GdnMatrixKind::Q4K => Ok(DenseFormat::Q4_K),
        GdnMatrixKind::Iq4Nl => Ok(DenseFormat::IQ4_NL),
        GdnMatrixKind::Iq4Xs => Ok(DenseFormat::IQ4_XS),
        _ => Err(DriverError::InvalidProjectionShape),
    }
}

fn allocate_for_lease<'a>(
    context: &'a Context<'_>,
    rows: usize,
    source: &GdnInputLease<'_, '_, '_>,
) -> Result<DeviceBuffer<'a>> {
    match allocate(context, rows) {
        Ok(output) => Ok(output),
        Err(error) => {
            if error == Error::CudaExecution {
                source.poison();
            }
            Err(error)
        }
    }
}

pub(super) fn project_retained(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    layout: GdnMatrixLayout,
    source: &GdnInputLease<'_, '_, '_>,
) -> Result<Box<[f32]>> {
    let GdnMatrixLayout { columns, rows, .. } = layout;
    // The actual device input comes only from the lease, never an unrelated buffer.
    let activation = source.activation(context, columns)?;
    let mut output = allocate_for_lease(context, rows, source)?;
    let operation = (|| {
        dispatch_projection(context, matrix, activation, &mut output, layout).map_err(driver_error)?;
        download(&output, rows)
    })();
    let cleanup = output.release().map_err(driver_error);
    if matches!(operation, Err(Error::CudaExecution)) || cleanup.is_err() {
        source.poison();
    }
    let values = operation?;
    cleanup?;
    Ok(values)
}

pub(super) fn convolve(
    context: &Context<'_>,
    history: &[f32],
    input: &[f32],
    weights: &[f32],
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<CandidatePair> {
    let (hist, x) = upload_convolution_inputs(context, history, input, weights)?;
    let owned = upload_unless_resident(context, resident, weights)?;
    let w = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let [mut next, mut raw, mut h] = allocate_convolution_outputs(context)?;
    let result = leleka_cuda_driver::GdnConvResult { next_history: &mut next, raw: &mut raw, activated: &mut h };
    context.gdn_conv_silu_f32(&hist, &x, w, result).map_err(driver_error)?;
    let values = download_convolution(&next, &raw, &h, shape_of(context))?;
    release_with_owned([hist, x, next, raw, h], owned)?;
    Ok(values)
}
fn upload_convolution_inputs<'a>(
    context: &'a Context<'_>,
    history: &[f32],
    input: &[f32],
    weights: &[f32],
) -> Result<(DeviceBuffer<'a>, DeviceBuffer<'a>)> {
    let shape = shape_of(context);
    validate_values(history, shape.history)?;
    validate_values(input, shape.channels)?;
    validate_values(weights, 4 * shape.channels)?;
    let hist = upload(context, history)?;
    let x = upload(context, input)?;
    Ok((hist, x))
}
fn allocate_convolution_outputs<'a>(context: &'a Context<'_>) -> Result<[DeviceBuffer<'a>; 3]> {
    let shape = shape_of(context);
    let next = allocate(context, shape.history)?;
    let raw = allocate(context, shape.channels)?;
    let h = allocate(context, shape.channels)?;
    Ok([next, raw, h])
}
fn download_convolution(
    next: &DeviceBuffer<'_>,
    raw: &DeviceBuffer<'_>,
    h: &DeviceBuffer<'_>,
    shape: GdnShape,
) -> Result<CandidatePair> {
    // Validate raw too: a later SiLU must never mask a failed convolution.
    let _raw = download(raw, shape.channels)?;
    let next_values = download(next, shape.history)?;
    let h_values = download(h, shape.channels)?;
    Ok((next_values, h_values))
}
pub(super) fn normalize_qk(context: &Context<'_>, h: &[f32], epsilon: f32) -> Result<Box<[f32]>> {
    let input = upload(context, h)?;
    // Fixed ABI writes only the query and key words of the channels. Initialize all other words.
    let channels = shape_of(context).channels;
    let zeros = zeros(channels)?;
    let mut output = upload(context, &zeros)?;
    context.gdn_qk_l2_f32(&input, &mut output, epsilon).map_err(driver_error)?;
    let values = download(&output, channels)?;
    release([input, output])?;
    Ok(values)
}
