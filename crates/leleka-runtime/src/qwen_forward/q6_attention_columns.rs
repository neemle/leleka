//! Isolated exact-math attention-column adapter. No serving route selects it.
//! Actual GR producers are borrowed until each corresponding row is consumed.
//! Full finite readback is retained; consuming GDN uploads that certified row.
#![allow(dead_code)]
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::qsa_index::{download, driver_error};
use super::{
    contract::{Error, LayerId, Result, Stage},
    dense_weight_cache::DenseWeightCache,
    gr::ResidualReady,
    qsa_index::validate_values,
    session::{QwenStepTxn, TargetStepOrigin, chunk::QwenChunkTxn},
};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, ModelBinding, QsaMatrixKind,
    QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Role {
    GdnQkv,
    QsaQ,
    QsaK,
    QsaV,
}
impl Role {
    fn rows(self) -> usize {
        match self {
            Self::GdnQkv => 10240,
            Self::QsaQ => 12288,
            Self::QsaK | Self::QsaV => 512,
        }
    }
    fn qsa(self) -> Option<QsaMatrixRole> {
        match self {
            Self::GdnQkv => None,
            Self::QsaQ => Some(QsaMatrixRole::Q),
            Self::QsaK => Some(QsaMatrixRole::K),
            Self::QsaV => Some(QsaMatrixRole::V),
        }
    }
}
#[derive(Clone)]
enum Provider {
    Gdn(Rc<GdnWeights>),
    Qsa(Rc<QsaWeights>),
}

/// The actual whole `tokens x 10,240` F32 output of ONE batched QKV projection,
/// kept on device (no readback, no re-upload) for the opt-in queued GDN rows.
/// Row `t` is bytes `[t*40,960, (t+1)*40,960)`; only the GDN row queue derives
/// that fixed range, and it scans it before use. The last holder releases the
/// allocation; a failed release poisons the shared transport flag.
pub(super) struct RetainedColumns<'ctx> {
    failed: Rc<Cell<bool>>,
    tokens: usize,
    buffer: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> RetainedColumns<'ctx> {
    fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let buffer = self.buffer.as_ref().ok_or(Error::IdentityMismatch)?;
        if buffer.len() != self.tokens * Role::GdnQkv.rows() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
}
impl Drop for RetainedColumns<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && buffer.release().is_err()
        {
            self.failed.set(true);
        }
    }
}
/// One certified, one-use device row: the shared owner and its row index.
pub(super) struct RetainedRow<'ctx> {
    columns: Rc<RetainedColumns<'ctx>>,
    row: usize,
}
impl<'ctx> RetainedRow<'ctx> {
    pub(super) fn parts(&self) -> Result<(&DeviceBuffer<'ctx>, usize)> {
        if self.row >= self.columns.tokens {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.columns.buffer()?, self.row))
    }
}

pub(super) struct ProjectionRow<'source, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    role: Role,
    source: &'source ResidualReady,
    provider: Provider,
    values: Option<Box<[f32]>>,
    // Exactly one of `values` / `retained` is present until the row is taken.
    retained: Option<(Rc<RetainedColumns<'ctx>>, usize)>,
}
impl<'ctx> ProjectionRow<'_, 'ctx> {
    pub(super) fn role(&self) -> Role {
        self.role
    }
    pub(super) fn is_retained(&self) -> bool {
        self.retained.is_some()
    }
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: Role,
    ) -> Result<()> {
        txn.validate_projection_branch(&self.origin)?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        let context = txn.cuda_context()?;
        cache.retained_context(binding, context)?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || self.layer != layer
            || self.role != role
            || !std::ptr::eq(self.source, input)
            || self.source.identity() != input.identity()
        {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        match &self.provider {
            Provider::Gdn(weights) => {
                let entry = cache.gdn(binding, layer.get())?;
                if !Rc::ptr_eq(weights, &entry.weights) || role != Role::GdnQkv {
                    return Err(Error::IdentityMismatch);
                }
            }
            Provider::Qsa(weights) => {
                let entry = cache.qsa(binding, layer.get())?;
                if !Rc::ptr_eq(weights, &entry.weights) || role.qsa().is_none() {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        match (&self.values, &self.retained) {
            (Some(values), None) => validate_values(values, role.rows())?,
            (None, Some((columns, row))) => {
                // The retained row's finiteness is proven on device by the GDN
                // row queue's first scan; only its identity is checked here.
                if role != Role::GdnQkv || *row >= columns.tokens {
                    return Err(Error::IdentityMismatch);
                }
                columns.buffer()?;
            }
            _ => return Err(Error::IdentityMismatch),
        }
        Ok(())
    }
    pub(super) fn take(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: Role,
    ) -> Result<Box<[f32]>> {
        self.validate(binding, cache, txn, layer, input, role)?;
        self.values.take().ok_or(Error::IdentityMismatch)
    }
    /// One-use device lend of a retained QKV row. A host row refuses here and a
    /// retained row refuses `take`; there is no conversion between the two.
    pub(super) fn take_retained(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        role: Role,
    ) -> Result<RetainedRow<'ctx>> {
        self.validate(binding, cache, txn, layer, input, role)?;
        let (columns, row) = self.retained.take().ok_or(Error::IdentityMismatch)?;
        Ok(RetainedRow { columns, row })
    }
}

/// A constructor cannot accept arbitrary host/device proof pairs or detached
/// activation data. Every row borrows its immutable actual ResidualReady.
/// GPU temporary allocations are all closed before publishing host rows.
pub(super) fn project<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
    role: Role,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    project_impl(binding, cache, chunk, layer, inputs, role, false)
}
/// Same batched Q6 projection, same admissions and same arithmetic, but the
/// completed device output is RETAINED instead of downloaded: GDN QKV only.
/// Rows can only be consumed by the opt-in queued GDN row (`take_retained`).
pub(super) fn project_retained<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    project_impl(binding, cache, chunk, layer, inputs, Role::GdnQkv, true)
}
#[allow(clippy::too_many_arguments)]
fn project_impl<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
    role: Role,
    retain: bool,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
        if role == Role::GdnQkv {
            crate::qwen_forward::owner_wall_profile::Stage::Gdn
        } else {
            crate::qwen_forward::owner_wall_profile::Stage::Qsa
        },
    );
    if retain && role != Role::GdnQkv {
        return Err(Error::IdentityMismatch);
    }
    let context = cache.retained_context(binding, chunk.context()?)?;
    let origin = chunk.original_session()?.target_origin()?;
    let tokens = inputs.len();
    if !(1..=64).contains(&tokens) || tokens != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    for (local, input) in inputs.iter().enumerate() {
        let index = chunk.micro_row_index(local)?;
        chunk.validate_attention_input(index, layer, input)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        let (token, position) = chunk.row_ids(index)?;
        input.identity().validate(token, position, layer)?;
        if input.identity().layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        if local > 0 {
            let previous = inputs[local - 1];
            if previous.identity().position().get().checked_add(1)
                != Some(input.identity().position().get())
            {
                return Err(Error::InvalidPosition);
            }
            if inputs[..local]
                .iter()
                .any(|prior| std::ptr::eq(*prior, *input))
            {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    let (matrix, provider) = match role {
        Role::GdnQkv => {
            let entry = cache.gdn(binding, layer.get())?;
            if entry.weights.shape(GdnMatrixRole::Qkv) != (2560, 10240) {
                return Err(Error::InvalidDimension);
            }
            let (matrix, kind) = cache.gdn_matrix(entry, GdnMatrixRole::Qkv)?;
            if kind != GdnMatrixKind::Q6K {
                return Err(Error::Unsupported(Stage::Gdn));
            }
            (matrix, Provider::Gdn(entry.weights.clone()))
        }
        _ => {
            let entry = cache.qsa(binding, layer.get())?;
            let matrix_role = role.qsa().ok_or(Error::IdentityMismatch)?;
            if entry.weights.shape(matrix_role) != (2560, role.rows()) {
                return Err(Error::InvalidDimension);
            }
            let (matrix, kind) = cache.qsa_matrix(entry, matrix_role)?;
            if kind != QsaMatrixKind::Q6K {
                return Err(Error::Unsupported(Stage::QsaIndex));
            }
            (matrix, Provider::Qsa(entry.weights.clone()))
        }
    };
    // Bounded host columns/outputs (<4MiB each) fit the chunk per-row ledger.
    // No device output is retained across scalar recurrence's128MiB preflight.
    let elements = tokens.checked_mul(2560).ok_or(Error::Overflow)?;
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(elements)
        .map_err(|_| Error::InputAllocation)?;
    for input in inputs {
        columns.extend_from_slice(input.mixed());
    }
    if retain {
        let modules = cache.chunk_modules(binding, context)?;
        let output = numeric_retained(context, matrix, &columns, role.rows(), tokens, modules)?;
        let shared = Rc::new(RetainedColumns {
            failed: modules.failure_flag().clone(),
            tokens,
            buffer: Some(output),
        });
        let mut result = Vec::new();
        result
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for (local, source) in inputs.iter().enumerate() {
            result.push(ProjectionRow {
                binding: binding.identity(),
                origin: origin.clone(),
                context,
                layer,
                role,
                source,
                provider: provider.clone(),
                values: None,
                retained: Some((shared.clone(), local)),
            });
        }
        return Ok(result);
    }
    let outputs = numeric(
        context,
        matrix,
        &columns,
        role.rows(),
        tokens,
        cache.chunk_modules(binding, context)?,
    )?;
    validate_values(
        &outputs,
        tokens.checked_mul(role.rows()).ok_or(Error::Overflow)?,
    )?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(tokens)
        .map_err(|_| Error::InputAllocation)?;
    for (source, values) in inputs.iter().zip(outputs.chunks_exact(role.rows())) {
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(role.rows())
            .map_err(|_| Error::InputAllocation)?;
        owned.extend_from_slice(values);
        result.push(ProjectionRow {
            binding: binding.identity(),
            origin: origin.clone(),
            context,
            layer,
            role,
            source,
            provider: provider.clone(),
            values: Some(owned.into_boxed_slice()),
            retained: None,
        });
    }
    Ok(result)
}

fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::chunk_modules::ChunkModules<'ctx>,
) -> Result<Box<[f32]>> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        let failed = modules.failure_flag();
        use leleka_cuda_driver::q6_layer_preview::Prepared;
        if failed.get() {
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=q6-shared-fence rows={rows} columns={tokens} allocated={} budget={} context_poisoned={}",
                context.allocated_bytes(),
                context.budget_bytes(),
                context.is_poisoned()
            );
            return Err(Error::CudaExecution);
        }
        if context
            .allocated_bytes()
            .checked_add(128 * 1024 * 1024)
            .is_none_or(|value| value > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let batch = modules.q6(context)?;
        let mut x: Option<DeviceBuffer<'ctx>> = None;
        let mut q: Option<Prepared<'ctx>> = None;
        let mut y: Option<DeviceBuffer<'ctx>> = None;
        #[cfg(test)]
        let mut driver_stage = "q6-input-upload";
        let operation = (|| {
            x = Some(super::qsa_index::upload(context, columns)?);
            #[cfg(test)]
            {
                driver_stage = "q6-output-allocate";
            }
            y = Some(
                context
                    .allocate(
                        tokens
                            .checked_mul(rows)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or(Error::Overflow)?,
                    )
                    .map_err(driver_error)?,
            );
            let engine = &*batch;
            #[cfg(test)]
            {
                driver_stage = "q6-quantize";
            }
            q = Some(
                engine
                    .prepare(
                        x.as_ref().ok_or(Error::IdentityMismatch)?,
                        rows,
                        2560,
                        tokens,
                    )
                    .map_err(driver_error)?,
            );
            #[cfg(test)]
            {
                driver_stage = "q6-project";
            }
            engine
                .project(
                    matrix,
                    q.as_ref().ok_or(Error::IdentityMismatch)?,
                    y.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)?;
            #[cfg(test)]
            {
                driver_stage = "q6-output-download";
            }
            download(
                y.as_ref().ok_or(Error::IdentityMismatch)?,
                tokens.checked_mul(rows).ok_or(Error::Overflow)?,
            )
        })();
        #[cfg(test)]
        if let Err(error) = &operation {
            eprintln!(
                "PUBLIC CUDA stage={driver_stage} rows={rows} columns={tokens} allocated={} budget={} shared_failed={} context_poisoned={} error={error:?}",
                context.allocated_bytes(),
                context.budget_bytes(),
                failed.get(),
                context.is_poisoned()
            );
        }
        if matches!(operation, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        let mut cleanup = Ok(());
        for buffer in [y.take(), x.take()].into_iter().flatten() {
            if let Err(error) = buffer.release() {
                #[cfg(test)]
                eprintln!(
                    "PUBLIC CUDA stage=q6-buffer-release rows={rows} columns={tokens} error={error:?}"
                );
                failed.set(true);
                if cleanup.is_ok() {
                    cleanup = Err(driver_error(error));
                }
            }
        }
        if let Some(prepared) = q.take()
            && let Err(error) = prepared.close()
        {
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=q6-prepared-close rows={rows} columns={tokens} error={error:?}"
            );
            failed.set(true);
            if cleanup.is_ok() {
                cleanup = Err(driver_error(error));
            }
        }
        operation.and_then(|output| cleanup.map(|()| output))
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    {
        let _ = (context, matrix, columns, rows, tokens, modules);
        Err(Error::Unsupported(Stage::Executor))
    }
}

// Identical admission, quantization and Q6 projection as `numeric`; the only
// difference is the end: the completed whole output allocation is returned
// un-downloaded (and un-scanned: the queued row scans its own range), while the
// input upload and the prepared activation are closed exactly as before.
fn numeric_retained<'ctx>(
    context: &'ctx Context<'ctx>,
    matrix: &DeviceBuffer<'_>,
    columns: &[f32],
    rows: usize,
    tokens: usize,
    modules: &super::chunk_modules::ChunkModules<'ctx>,
) -> Result<DeviceBuffer<'ctx>> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        let failed = modules.failure_flag();
        use leleka_cuda_driver::q6_layer_preview::Prepared;
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        if context
            .allocated_bytes()
            .checked_add(128 * 1024 * 1024)
            .is_none_or(|value| value > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let batch = modules.q6(context)?;
        let mut x: Option<DeviceBuffer<'ctx>> = None;
        let mut q: Option<Prepared<'ctx>> = None;
        let mut y: Option<DeviceBuffer<'ctx>> = None;
        let operation = (|| {
            x = Some(super::qsa_index::upload(context, columns)?);
            y = Some(
                context
                    .allocate(
                        tokens
                            .checked_mul(rows)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or(Error::Overflow)?,
                    )
                    .map_err(driver_error)?,
            );
            let engine = &*batch;
            q = Some(
                engine
                    .prepare(
                        x.as_ref().ok_or(Error::IdentityMismatch)?,
                        rows,
                        2560,
                        tokens,
                    )
                    .map_err(driver_error)?,
            );
            engine
                .project(
                    matrix,
                    q.as_ref().ok_or(Error::IdentityMismatch)?,
                    y.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)
        })();
        if matches!(operation, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        let mut cleanup = Ok(());
        if let Some(buffer) = x.take()
            && let Err(error) = buffer.release()
        {
            failed.set(true);
            cleanup = Err(driver_error(error));
        }
        if let Some(prepared) = q.take()
            && let Err(error) = prepared.close()
        {
            failed.set(true);
            if cleanup.is_ok() {
                cleanup = Err(driver_error(error));
            }
        }
        // The output is kept only when the projection AND every cleanup were
        // clean; otherwise it is released here and the primary error returned.
        match operation.and(cleanup) {
            Ok(()) => y.take().ok_or(Error::IdentityMismatch),
            Err(primary) => {
                if let Some(buffer) = y.take()
                    && buffer.release().is_err()
                {
                    failed.set(true);
                }
                Err(primary)
            }
        }
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    {
        let _ = (context, matrix, columns, rows, tokens, modules);
        Err(Error::Unsupported(Stage::Executor))
    }
}
