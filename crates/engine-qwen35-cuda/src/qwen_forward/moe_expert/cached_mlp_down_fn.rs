//! Moved out of the parent module by STRA-338: fn cached_mlp_down, fn cached_gate_up_scoped.

use super::project_matrix_fn::{MatrixDims, gate_up_dims, gate_up_prepared_format};
#[allow(unused_imports)]
use super::*;

fn check_origin(origin: &DownOrigin, binding: &ModelBinding, weights: &MoeExpertWeights) -> Result<()> {
    if !origin.binding.matches(&binding.identity())
        || !weights.matches(&binding.identity(), origin.identity.layer().get())
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

fn swiglu_hidden(
    context: &Context<'_>,
    scope: &DownScope<'_>,
    gate: &TransportBuffer<'_>,
    up: &TransportBuffer<'_>,
    hidden: &mut TransportBuffer<'_>,
) -> Result<()> {
    let swiglu = context.moe_swiglu_f32(gate.buffer()?, up.buffer()?, hidden.buffer_mut()?).map_err(driver_error);
    scope.record(&swiglu);
    swiglu?;
    let readback = download_f32(hidden.buffer()?, FF);
    scope.record(&readback);
    readback?;
    Ok(())
}

fn project_down<'ctx>(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
    hidden: &TransportBuffer<'_>,
) -> Result<RetainedDown<'ctx>> {
    cache.validate(binding, context)?;
    let (columns, rows) = weights.shape(selection, MoeMatrixRole::Down).map_err(binding_error)?;
    let kind = weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
    if columns != FF || rows != N {
        return Err(Error::InvalidDimension);
    }
    let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
    let numeric_selection = match selection {
        MoeExpertSelection::Routed { slot } => DownSelection::Routed(slot),
        MoeExpertSelection::Shared => DownSelection::Shared,
    };
    scope.project(numeric_selection, |output| {
        launch_cached_projection(context, kind, matrix, hidden.buffer()?, output, rows, columns)
    })
}

/// Records the Down result, then attempts every owned close; the primary failure wins over cleanup failures.
fn close_down_parts<'ctx>(
    scope: &DownScope<'ctx>,
    result: Result<RetainedDown<'ctx>>,
    gate: TransportBuffer<'ctx>,
    up: TransportBuffer<'ctx>,
    hidden: TransportBuffer<'ctx>,
) -> Result<RetainedDown<'ctx>> {
    scope.record(&result);
    let gate_close = gate.close();
    let up_close = up.close();
    let hidden_close = hidden.close();
    let output = result?;
    gate_close?;
    up_close?;
    hidden_close?;
    Ok(output)
}

/// Gate and Up of one expert plus the hidden buffer they feed; a failure closes every owner already made.
fn gate_up_hidden<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    (activation, prepared): (&DeviceBuffer<'_>, Option<&RoutedGateUpQ8<'_>>),
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
) -> Result<(TransportBuffer<'ctx>, TransportBuffer<'ctx>, TransportBuffer<'ctx>)> {
    let scoped = |cache: &mut MoeWeightCache<'_>, role| {
        cached_gate_up_scoped(context, binding, weights, selection, role, activation, cache, prepared, scope)
    };
    let gate = scoped(cache, MoeMatrixRole::Gate)?;
    let up = match scoped(cache, MoeMatrixRole::Up) {
        Ok(up) => up,
        Err(primary) => {
            let _ = gate.close();
            return Err(primary);
        }
    };
    match scope.allocate(FF * 4) {
        Ok(hidden) => Ok((gate, up, hidden)),
        Err(primary) => {
            let _ = gate.close();
            let _ = up.close();
            Err(primary)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cached_mlp_down<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
    scope: &DownScope<'ctx>,
    origin: &Rc<DownOrigin>,
) -> Result<ActualDown<'ctx>> {
    check_origin(origin, binding, weights)?;
    let inputs = (activation, prepared);
    let (gate, up, mut hidden) = gate_up_hidden(context, binding, weights, selection, inputs, cache, scope)?;
    let result = swiglu_hidden(context, scope, &gate, &up, &mut hidden)
        .and_then(|()| project_down(context, binding, weights, selection, cache, scope, &hidden));
    close_down_parts(scope, result, gate, up, hidden).map(|output| ActualDown {
        origin: Rc::clone(origin),
        selection,
        output,
    })
}
fn launch_scoped_gate_up(
    context: &Context<'_>,
    matrix: CachedMoeMatrix<'_, '_>,
    dims: MatrixDims,
    selection: MoeExpertSelection,
    prepared: Option<&RoutedGateUpQ8<'_>>,
    activation: &DeviceBuffer<'_>,
    output: &mut TransportBuffer<'_>,
) -> Result<()> {
    match prepared {
        Some(prepared) => {
            let format = gate_up_prepared_format(selection, dims.kind)?;
            launch_cached_prepared(context, matrix, prepared, output.buffer_mut()?, format)?;
        }
        None => {
            launch_cached_projection(
                context,
                dims.kind,
                matrix,
                activation,
                output.buffer_mut()?,
                dims.rows,
                dims.columns,
            )?;
        }
    }
    download_f32(output.buffer()?, FF).map(|_| ())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cached_gate_up_scoped<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
    scope: &DownScope<'ctx>,
) -> Result<TransportBuffer<'ctx>> {
    let dims = gate_up_dims(weights, selection, role)?;
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    let mut output = scope.allocate(FF * 4)?;
    let result = launch_scoped_gate_up(context, matrix, dims, selection, prepared, activation, &mut output);
    scope.record(&result);
    if let Err(primary) = result {
        let _ = output.close();
        return Err(primary);
    }
    Ok(output)
}
