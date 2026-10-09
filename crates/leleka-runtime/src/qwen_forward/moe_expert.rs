//! Artifact-bound selected experts and one independent shared expert.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::gr::ResidualReady;
use super::moe_route::RoutedExperts;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, InputBindingError, ModelBinding, MoeExpertBlock, MoeExpertSelection,
    MoeExpertWeights, MoeMatrixKind, MoeMatrixRole,
};
use leleka_cuda_driver::{
    Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind, ProjectionSpec,
    Q5KProjectionShape, Q6KProjectionShape, RoutedFormat,
};
const N: usize = 2560;
const FF: usize = 640;
const K: usize = 10;
const TILE: usize = 64;
// Covers largest64-row Q6 matrix134400B, input/candidates/parts,
// scalarweights and private projection scratch/status; no whole bank resident.
const DEVICE_PEAK: usize = 512 * 1024;
pub(super) struct ExpertReady {
    binding: BindingIdentity,
    identity: TokenLayer,
    values: Box<[f32]>,
}
impl ExpertReady {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, N)
    }
    fn from_completed(
        binding: BindingIdentity,
        identity: TokenLayer,
        values: Box<[f32]>,
    ) -> Result<Self> {
        validate_values(&values, N)?;
        Ok(Self {
            binding,
            identity,
            values,
        })
    }
}
pub(crate) struct MoeExpertStage;
impl MoeExpertStage {
    pub(super) fn execute(
        binding: &ModelBinding,
        layer: LayerId,
        route: RoutedExperts,
        input: &ResidualReady,
        txn: &mut QwenStepTxn,
    ) -> Result<ExpertReady> {
        txn.validate_binding(&binding.identity())?;
        route.validate_binding(&binding.identity())?;
        route.validate_for(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        if input.identity() != route.identity() || layer.get() >= binding.layer_count() {
            return Err(Error::IdentityMismatch);
        }
        txn.validate_input(txn.token(), txn.position())?;
        validate_values(input.mixed(), N)?;
        let context = txn.cuda_context()?;
        admit_budget(context.allocated_bytes(), context.budget_bytes())?;
        let ids = std::array::from_fn(|i| route.experts()[i].get());
        // All seven descriptors and all ten IDs admitted before CUDA work.
        let weights = binding
            .moe_expert_weights(layer.get(), ids)
            .map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let activation = upload_f32(context, input.mixed())?;
        let result = execute_cuda(context, binding, &weights, &activation, &route);
        let release = activation.release().map_err(driver_error);
        let values = result?;
        release?;
        ExpertReady::from_completed(binding.identity(), route.identity(), values)
    }
}
fn execute_cuda(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
) -> Result<Box<[f32]>> {
    let mut parts = Vec::new();
    parts
        .try_reserve_exact(K * N)
        .map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let output = expert_mlp(
            context,
            binding,
            weights,
            MoeExpertSelection::Routed { slot },
            activation,
        )?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    let shared = expert_mlp(
        context,
        binding,
        weights,
        MoeExpertSelection::Shared,
        activation,
    )?;
    let shared_input = upload_f32(context, &shared)?;
    let scalar_weights = upload_bytes(context, weights.shared_gate())?;
    let mut scalar = context.allocate(4).map_err(driver_error)?;
    context
        .moe_shared_scalar_f32_bf16(activation, &scalar_weights, &mut scalar)
        .map_err(driver_error)?;
    let scalar_value = download_f32(&scalar, 1)?;
    if !(0.0..=1.0).contains(&scalar_value[0]) {
        return Err(Error::NonFinite);
    }
    let mut scaled = context.allocate(N * 4).map_err(driver_error)?;
    context
        .moe_shared_scale_f32(&shared_input, &scalar, &mut scaled)
        .map_err(driver_error)?;
    download_f32(&scaled, N)?;
    for buffer in [scalar, scalar_weights, shared_input] {
        buffer.release().map_err(driver_error)?;
    }
    let parts = upload_f32(context, &parts)?;
    let route_values: [f32; K] = std::array::from_fn(|i| route.weights()[i].get());
    let route_weights = upload_f32(context, &route_values)?;
    let mut output = context.allocate(N * 4).map_err(driver_error)?;
    // Source default DOUBLE accumulation; shared already scalar-scaled.
    context
        .moe_combine_f64(&parts, &route_weights, &scaled, &mut output)
        .map_err(driver_error)?;
    let result = download_f32(&output, N)?;
    for buffer in [output, route_weights, parts, scaled] {
        buffer.release().map_err(driver_error)?;
    }
    Ok(result)
}
fn expert_mlp(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    activation: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let gate = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Gate,
        activation,
    )?;
    let up = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Up,
        activation,
    )?;
    let gate = upload_f32(context, &gate)?;
    let up = upload_f32(context, &up)?;
    let mut hidden = context.allocate(FF * 4).map_err(driver_error)?;
    context
        .moe_swiglu_f32(&gate, &up, &mut hidden)
        .map_err(driver_error)?;
    download_f32(&hidden, FF)?;
    gate.release().map_err(driver_error)?;
    up.release().map_err(driver_error)?;
    let result = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Down,
        &hidden,
    );
    let release = hidden.release().map_err(driver_error);
    match result {
        Err(error) => Err(error),
        Ok(values) => {
            release?;
            Ok(values)
        }
    }
}
fn project_matrix(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let expected_kind = weights.kind(selection, role).map_err(binding_error)?;
    collect_rows(rows, |first, count| {
        let block: MoeExpertBlock = binding
            .moe_expert_block(weights, selection, role, first, count)
            .map_err(binding_error)?;
        if block.kind() != expected_kind || block.columns() != columns || block.rows() != count {
            return Err(Error::InvalidDimension);
        }
        let matrix = upload_bytes(context, block.bytes())?;
        let mut output = context.allocate(count * 4).map_err(driver_error)?;
        launch_projection(
            context,
            block.kind(),
            &matrix,
            activation,
            &mut output,
            count,
            columns,
        )?;
        let result = download_f32(&output, count)?;
        output.release().map_err(driver_error)?;
        matrix.release().map_err(driver_error)?;
        Ok(result)
    })
}
// Assemble completed GPU readbacks only, never host projection/math.
fn collect_rows(
    rows: usize,
    mut read: impl FnMut(usize, usize) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    if ![FF, N].contains(&rows) {
        return Err(Error::InvalidDimension);
    }
    let mut candidate = Vec::new();
    candidate
        .try_reserve_exact(rows)
        .map_err(|_| Error::InputAllocation)?;
    for first in (0..rows).step_by(TILE) {
        let count = TILE.min(rows - first);
        let values = read(first, count)?;
        validate_values(&values, count)?;
        candidate.extend_from_slice(&values);
    }
    Ok(candidate.into_boxed_slice())
}
fn launch_projection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    rows: usize,
    columns: usize,
) -> Result<()> {
    use MoeMatrixKind as K;
    let projection = match kind {
        K::Q5K => {
            return context
                .q5_k_q8_1(
                    matrix,
                    activation,
                    output,
                    Q5KProjectionShape { rows, columns },
                )
                .map_err(driver_error);
        }
        K::Q6K => {
            return context
                .q6_k_q8_1(
                    matrix,
                    activation,
                    output,
                    Q6KProjectionShape { rows, columns },
                )
                .map_err(driver_error);
        }
        K::Q4K => ProjectionKind::Dense(DenseFormat::Q4_K),
        K::DenseIq4Xs => ProjectionKind::Dense(DenseFormat::IQ4_XS),
        K::Q8_0 => ProjectionKind::Dense(DenseFormat::Q8_0),
        K::DenseIq4Nl => ProjectionKind::Dense(DenseFormat::IQ4_NL),
        K::Iq3Xxs => ProjectionKind::Routed(RoutedFormat::IQ3_XXS),
        K::Iq3S => ProjectionKind::Routed(RoutedFormat::IQ3_S),
        K::Iq2S => ProjectionKind::Routed(RoutedFormat::IQ2_S),
        K::RoutedIq4Xs => ProjectionKind::Routed(RoutedFormat::IQ4_XS),
        K::RoutedIq4Nl => ProjectionKind::Routed(RoutedFormat::IQ4_NL),
        K::Q2_0 => ProjectionKind::Routed(RoutedFormat::Q2_0),
    };
    context
        .project_q8_1(
            matrix,
            activation,
            output,
            ProjectionSpec {
                kind: projection,
                rows,
                columns,
            },
        )
        .map_err(driver_error)
}
fn admit_budget(allocated: usize, budget: usize) -> Result<()> {
    if allocated.checked_add(DEVICE_PEAK).ok_or(Error::Overflow)? > budget {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn validate_values(values: &[f32], expected: usize) -> Result<()> {
    if values.len() != expected {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn upload_bytes<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(bytes).map_err(driver_error)?;
    Ok(buffer)
}
fn upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    validate_values(values, values.len())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_bytes(context, &bytes)
}
fn download_f32(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let mut bytes = Vec::new();
    let byte_count = count.checked_mul(4).ok_or(Error::Overflow)?;
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| Error::InputAllocation)?;
    bytes.resize(byte_count, 0);
    buffer.copy_to(&mut bytes).map_err(driver_error)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word)),
    );
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
        _ => Error::InvalidDimension,
    }
}
fn driver_error(error: DriverError) -> Error {
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::MoeExpert),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completed_tiles_keep_all_rows_and_late_failure_withholds_candidate() {
        let values = collect_rows(N, |first, count| {
            Ok((first..first + count)
                .map(|i| i as f32)
                .collect::<Vec<_>>()
                .into_boxed_slice())
        })
        .unwrap();
        assert_eq!(values[0], 0.0);
        assert_eq!(values[639], 639.0);
        assert_eq!(values[2559], 2559.0);
        for error in [
            Error::InputRead,
            Error::InputAllocation,
            Error::CudaExecution,
        ] {
            let mut calls = 0;
            let result = collect_rows(N, |first, count| {
                calls += 1;
                if first == 2496 {
                    Err(error)
                } else {
                    Ok(vec![1.0; count].into_boxed_slice())
                }
            });
            assert_eq!(result, Err(error));
            assert_eq!(calls, 40);
        }
        assert_eq!(
            collect_rows(639, |_, _| unreachable!()),
            Err(Error::InvalidDimension)
        );
    }
    #[test]
    fn nonfinite_last_expert_output_refuses_and_signedzero_is_retained() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let result = collect_rows(N, |first, count| {
                let mut values = vec![-0.0; count];
                if first == 2496 {
                    values[63] = bad;
                }
                Ok(values.into_boxed_slice())
            });
            assert_eq!(result, Err(Error::NonFinite));
        }
        let zeros = collect_rows(FF, |_, count| Ok(vec![-0.0; count].into_boxed_slice())).unwrap();
        assert!(zeros.iter().all(|v| v.to_bits() == 0x80000000));
        assert_eq!(admit_budget(1, DEVICE_PEAK + 1), Ok(()));
        assert_eq!(admit_budget(1, DEVICE_PEAK), Err(Error::InputAllocation));
        assert_eq!(admit_budget(usize::MAX, usize::MAX), Err(Error::Overflow));
    }
}
