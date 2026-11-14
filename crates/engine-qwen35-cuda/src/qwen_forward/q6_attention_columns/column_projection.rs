//! Q6_K projection of attention input columns (GDN QKV or a QSA role) for a run of consecutive rows: validates that
//! every input is a certified attention input of its layer, then projects and returns rows on the host or retained
//! on the device (GDN QKV only).

use super::{
    Cell, ColumnKey, ColumnTarget, Context, DenseWeightCache, DeviceBuffer, Error, GdnMatrixKind, GdnMatrixRole,
    GrRole, LayerId, ModelBinding, ProjectionRow, Provider, Q6Job, QsaMatrixKind, QwenChunkTxn, Rc, ResidualReady,
    Result, RetainedColumns, Role, Stage, TargetStepOrigin, numeric, numeric_retained, validate_values,
};

/// The rows of one projection: everything but the source and the values.
struct RowFactory<'b, 'ctx> {
    binding: &'b ModelBinding,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    role: Role,
    provider: Provider,
}

impl<'ctx> RowFactory<'_, 'ctx> {
    fn row<'source>(
        &self,
        source: &'source ResidualReady,
        values: Option<Box<[f32]>>,
        retained: Option<(Rc<RetainedColumns<'ctx>>, usize)>,
    ) -> ProjectionRow<'source, 'ctx> {
        ProjectionRow {
            binding: self.binding.identity(),
            origin: self.origin.clone(),
            context: self.context,
            layer: self.layer,
            role: self.role,
            source,
            provider: self.provider.clone(),
            values,
            retained,
        }
    }
}

/// Every input is a certified attention input of its layer, from one session, at consecutive positions.
fn check_inputs(
    binding: &ModelBinding,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&ResidualReady],
) -> Result<()> {
    let tokens = inputs.len();
    if !(1..=64).contains(&tokens) || tokens != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    for (local, input) in inputs.iter().enumerate() {
        check_row(binding, chunk, layer, (local, input))?;
        if local > 0 {
            check_successor(inputs[local - 1], input, &inputs[..local])?;
        }
    }
    Ok(())
}

/// The row is a certified attention input of the layer, with finite values.
fn check_row(
    binding: &ModelBinding,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    row: (usize, &ResidualReady),
) -> Result<()> {
    let (local, input) = row;
    let index = chunk.micro_row_index(local)?;
    chunk.validate_attention_input(index, layer, input)?;
    input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    let (token, position) = chunk.row_ids(index)?;
    input.identity().validate(token, position, layer)?;
    if input.identity().layer() != layer {
        return Err(Error::IdentityMismatch);
    }
    validate_values(input.mixed(), 2560)
}

/// `input` follows `previous` by one position and is none of the `earlier` inputs.
fn check_successor(previous: &ResidualReady, input: &ResidualReady, earlier: &[&ResidualReady]) -> Result<()> {
    if previous.identity().position().get().checked_add(1) != Some(input.identity().position().get()) {
        return Err(Error::InvalidPosition);
    }
    if earlier.iter().any(|prior| std::ptr::eq(*prior, input)) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

/// The layer's Q6_K GDN QKV matrix and its provider.
fn gdn_matrix_of<'c, 'ctx>(
    cache: &'c DenseWeightCache<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
) -> Result<(&'c DeviceBuffer<'ctx>, Provider)> {
    let entry = cache.gdn(binding, layer.get())?;
    if entry.weights.shape(GdnMatrixRole::Qkv) != (2560, 10240) {
        return Err(Error::InvalidDimension);
    }
    let (matrix, kind) = cache.gdn_matrix(entry, GdnMatrixRole::Qkv)?;
    if kind != GdnMatrixKind::Q6K {
        return Err(Error::Unsupported(Stage::Gdn));
    }
    Ok((matrix, Provider::Gdn(entry.weights.clone())))
}

/// The layer's Q6_K matrix of the role and the provider that names its owner.
fn project_matrix<'c, 'ctx>(
    cache: &'c DenseWeightCache<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    role: Role,
) -> Result<(&'c DeviceBuffer<'ctx>, Provider)> {
    if role == Role::GdnQkv {
        return gdn_matrix_of(cache, binding, layer);
    }
    let entry = cache.qsa(binding, layer.get())?;
    let matrix_role = role.qsa().ok_or(Error::IdentityMismatch)?;
    if entry.weights.shape(matrix_role) != (2560, role.rows()) {
        return Err(Error::InvalidDimension);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, matrix_role)?;
    if kind != QsaMatrixKind::Q6K {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    Ok((matrix, Provider::Qsa(entry.weights.clone())))
}

/// Bounded host columns (<4MiB) fit the chunk per-row ledger. No device output is retained across scalar recurrence's
/// 128MiB preflight.
fn host_columns(inputs: &[&ResidualReady]) -> Result<Vec<f32>> {
    let elements = inputs.len().checked_mul(2560).ok_or(Error::Overflow)?;
    let mut columns = Vec::new();
    columns.try_reserve_exact(elements).map_err(|_| Error::InputAllocation)?;
    for input in inputs {
        columns.extend_from_slice(input.mixed());
    }
    Ok(columns)
}

/// The projected rows copied out to the host, one owned row per input.
fn host_rows<'source, 'ctx>(
    factory: &RowFactory<'_, 'ctx>,
    inputs: &[&'source ResidualReady],
    outputs: &[f32],
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    let rows = factory.role.rows();
    validate_values(outputs, inputs.len().checked_mul(rows).ok_or(Error::Overflow)?)?;
    let mut result = Vec::new();
    result.try_reserve_exact(inputs.len()).map_err(|_| Error::InputAllocation)?;
    for (source, values) in inputs.iter().zip(outputs.chunks_exact(rows)) {
        let mut owned = Vec::new();
        owned.try_reserve_exact(rows).map_err(|_| Error::InputAllocation)?;
        owned.extend_from_slice(values);
        result.push(factory.row(source, Some(owned.into_boxed_slice()), None));
    }
    Ok(result)
}

/// The projected rows left on the device, one shared owner and each input's row index in it.
fn retained_rows<'source, 'ctx>(
    factory: &RowFactory<'_, 'ctx>,
    inputs: &[&'source ResidualReady],
    device: (Rc<Cell<bool>>, DeviceBuffer<'ctx>),
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    let (failed, buffer) = device;
    let shared = Rc::new(RetainedColumns { failed, tokens: inputs.len(), buffer: Some(buffer) });
    let mut result = Vec::new();
    result.try_reserve_exact(inputs.len()).map_err(|_| Error::InputAllocation)?;
    for (local, source) in inputs.iter().enumerate() {
        result.push(factory.row(source, None, Some((shared.clone(), local))));
    }
    Ok(result)
}

/// The test build profiles the wall time of the owner (GDN or QSA) around a projection.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn wall_scope(role: Role) -> crate::qwen_forward::owner_wall_profile::Scope {
    crate::qwen_forward::owner_wall_profile::Scope::begin(if role == Role::GdnQkv {
        crate::qwen_forward::owner_wall_profile::Stage::Gdn
    } else {
        crate::qwen_forward::owner_wall_profile::Stage::Qsa
    })
}

#[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn wall_scope(_role: Role) {}

pub(super) fn project_impl<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    inputs: &[&'source ResidualReady],
    target: ColumnTarget,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    let ColumnTarget { key: ColumnKey { layer, role }, is_retained: retain } = target;
    let _owner_wall_scope = wall_scope(role);
    if retain && role != Role::GdnQkv {
        return Err(Error::IdentityMismatch);
    }
    let context = cache.retained_context(binding, chunk.context()?)?;
    let origin = chunk.original_session()?.target_origin()?;
    check_inputs(binding, chunk, layer, inputs)?;
    let (matrix, provider) = project_matrix(cache, binding, layer, role)?;
    let columns = host_columns(inputs)?;
    let factory = RowFactory { binding, origin, context, layer, role, provider };
    produce_rows(&factory, (cache, matrix, &columns), inputs, retain)
}

/// Run the Q6_K projection of the host columns and wrap its output in rows: left on the device, or copied to the host.
fn produce_rows<'source, 'ctx>(
    factory: &RowFactory<'_, 'ctx>,
    work: (&DenseWeightCache<'ctx>, &DeviceBuffer<'_>, &[f32]),
    inputs: &[&'source ResidualReady],
    retain: bool,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    let (cache, matrix, columns) = work;
    let modules = cache.chunk_modules(factory.binding, factory.context)?;
    let (context, rows, tokens) = (factory.context, factory.role.rows(), inputs.len());
    let job = Q6Job { context, matrix, columns, rows, tokens };
    if retain {
        let output = numeric_retained(job, modules)?;
        return retained_rows(factory, inputs, (modules.failure_flag().clone(), output));
    }
    host_rows(factory, inputs, &numeric(job, modules)?)
}
