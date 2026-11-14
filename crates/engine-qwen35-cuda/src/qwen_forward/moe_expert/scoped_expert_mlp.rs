//! Expert MLP on cached weights whose Down output is minted inside a step-local `DownScope` (Gate, Up, SwiGLU, Down).
//! Gate, Up and hidden stay on the device as scope-owned buffers; the Down result is recorded under the scope's
//! origin and every owner is closed after use, the primary failure winning over cleanup failures.

use super::expert_matrix_projection::{MatrixDims, gate_up_dims, gate_up_prepared_format};
use super::{
    ActualDown, BoundExpert, CachedMoeMatrix, Context, DeclaredMatrix, DownOrigin, DownScope, DownSelection, Error,
    ExpertActivation, ExpertMatrix, FF, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole,
    MoeWeightCache, N, Rc, Result, RetainedDown, TransportBuffer, binding_error, download_f32, driver_error,
    launch_cached_prepared, launch_cached_projection,
};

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

/// The step-local scope that records a Down computation and the origin its results are minted under.
#[derive(Clone, Copy)]
pub(super) struct DownProvenance<'a, 'ctx> {
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origin: &'a Rc<DownOrigin>,
}

fn project_down<'ctx>(
    context: &Context<'_>,
    expert: BoundExpert<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
    hidden: &TransportBuffer<'_>,
) -> Result<RetainedDown<'ctx>> {
    let BoundExpert { binding, weights, selection } = expert;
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
        launch_cached_projection(context, MatrixDims { kind, rows, columns }, matrix, hidden.buffer()?, output)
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
    expert: BoundExpert<'_>,
    activation: ExpertActivation<'_, '_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
) -> Result<(TransportBuffer<'ctx>, TransportBuffer<'ctx>, TransportBuffer<'ctx>)> {
    let scoped = |cache: &mut MoeWeightCache<'_>, role| {
        cached_gate_up_scoped(context, ExpertMatrix { expert, role }, activation, cache, scope)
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

pub(super) fn cached_mlp_down<'ctx>(
    context: &'ctx Context<'ctx>,
    expert: BoundExpert<'_>,
    activation: ExpertActivation<'_, '_>,
    cache: &mut MoeWeightCache<'_>,
    provenance: DownProvenance<'_, 'ctx>,
) -> Result<ActualDown<'ctx>> {
    let DownProvenance { scope, origin } = provenance;
    check_origin(origin, expert.binding, expert.weights)?;
    let (gate, up, mut hidden) = gate_up_hidden(context, expert, activation, cache, scope)?;
    let result = swiglu_hidden(context, scope, &gate, &up, &mut hidden)
        .and_then(|()| project_down(context, expert, cache, scope, &hidden));
    close_down_parts(scope, result, gate, up, hidden).map(|output| ActualDown {
        origin: Rc::clone(origin),
        selection: expert.selection,
        output,
    })
}
fn launch_scoped_gate_up(
    context: &Context<'_>,
    matrix: CachedMoeMatrix<'_, '_>,
    declared: DeclaredMatrix,
    activation: ExpertActivation<'_, '_>,
    output: &mut TransportBuffer<'_>,
) -> Result<()> {
    let DeclaredMatrix { selection, dims, .. } = declared;
    match activation.prepared {
        Some(prepared) => {
            let format = gate_up_prepared_format(selection, dims.kind)?;
            launch_cached_prepared(context, matrix, prepared, output.buffer_mut()?, format)?;
        }
        None => {
            launch_cached_projection(context, dims, matrix, activation.buffer, output.buffer_mut()?)?;
        }
    }
    download_f32(output.buffer()?, FF).map(|_| ())
}

pub(super) fn cached_gate_up_scoped<'ctx>(
    context: &'ctx Context<'ctx>,
    requested: ExpertMatrix<'_>,
    activation: ExpertActivation<'_, '_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
) -> Result<TransportBuffer<'ctx>> {
    let ExpertMatrix { expert: BoundExpert { binding, weights, selection }, role } = requested;
    let dims = gate_up_dims(weights, selection, role)?;
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    let mut output = scope.allocate(FF * 4)?;
    let declared = DeclaredMatrix { selection, role, dims };
    let result = launch_scoped_gate_up(context, matrix, declared, activation, &mut output);
    scope.record(&result);
    if let Err(primary) = result {
        let _ = output.close();
        return Err(primary);
    }
    Ok(output)
}
