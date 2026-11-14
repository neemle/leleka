//! One expert MLP (Gate and Up, SwiGLU, Down) returning host values, on the uncached diagnostic path or on cached
//! weights. The uncached path keeps its original download and re-upload chain; the cached path keeps Gate/Up on the
//! device. Release of every owned buffer is attempted after the last use and a cleanup failure withholds a finished
//! candidate.

use super::expert_matrix_projection::{gate_up_dims, gate_up_prepared_format};
use super::{
    BoundExpert, Context, DeviceBuffer, ExpertActivation, ExpertMatrix, FF, MoeMatrixRole, MoeWeightCache, Result,
    download_f32, driver_error, launch_cached_prepared, launch_cached_projection, project_matrix, upload_f32,
};

pub(super) fn expert_mlp(
    context: &Context<'_>,
    expert: BoundExpert<'_>,
    activation: ExpertActivation<'_, '_>,
    mut cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    if let Some(cache) = cache.as_deref_mut() {
        return cached_expert_mlp(context, expert, activation, cache);
    }
    // Genuine uncached diagnostic: keep its original download/reupload chain.
    let project = |role, cache: Option<&mut MoeWeightCache<'_>>| {
        project_matrix(context, ExpertMatrix { expert, role }, activation, cache)
    };
    let gate = project(MoeMatrixRole::Gate, cache.as_deref_mut())?;
    let up = project(MoeMatrixRole::Up, cache.as_deref_mut())?;
    let hidden = uncached_hidden(context, gate, up)?;
    let down = ExpertMatrix { expert, role: MoeMatrixRole::Down };
    let result = project_matrix(context, down, ExpertActivation { buffer: &hidden, prepared: None }, cache);
    let release = hidden.release().map_err(driver_error);
    match result {
        Err(error) => Err(error),
        Ok(values) => {
            release?;
            Ok(values)
        }
    }
}
fn cached_expert_mlp(
    context: &Context<'_>,
    expert: BoundExpert<'_>,
    activation: ExpertActivation<'_, '_>,
    cache: &mut MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let project = |role, cache: &mut MoeWeightCache<'_>| {
        project_cached_gate_up(context, ExpertMatrix { expert, role }, activation, cache)
    };
    let gate = project(MoeMatrixRole::Gate, cache)?;
    let up = match project(MoeMatrixRole::Up, cache) {
        Ok(up) => up,
        Err(primary) => {
            let _ = gate.release();
            return Err(primary);
        }
    };
    finish_cached_mlp(context, gate, up, |hidden| {
        let down = ExpertMatrix { expert, role: MoeMatrixRole::Down };
        project_matrix(context, down, ExpertActivation { buffer: hidden, prepared: None }, Some(cache))
    })
}
/// Re-uploads the host Gate/Up of the uncached diagnostic and returns the checked SwiGLU hidden buffer.
fn uncached_hidden<'ctx>(context: &'ctx Context<'_>, gate: Box<[f32]>, up: Box<[f32]>) -> Result<DeviceBuffer<'ctx>> {
    let gate = upload_f32(context, &gate)?;
    let up = upload_f32(context, &up)?;
    let mut hidden = context.allocate(FF * 4).map_err(driver_error)?;
    context.moe_swiglu_f32(&gate, &up, &mut hidden).map_err(driver_error)?;
    download_f32(&hidden, FF)?;
    gate.release().map_err(driver_error)?;
    up.release().map_err(driver_error)?;
    Ok(hidden)
}
pub(super) fn project_cached_gate_up<'ctx>(
    context: &'ctx Context<'_>,
    requested: ExpertMatrix<'_>,
    activation: ExpertActivation<'_, '_>,
    cache: &mut MoeWeightCache<'_>,
) -> Result<DeviceBuffer<'ctx>> {
    let ExpertMatrix { expert: BoundExpert { binding, weights, selection }, role } = requested;
    let dims = gate_up_dims(weights, selection, role)?;
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    project_retained_gate_up(context, |output| match activation.prepared {
        Some(prepared) => {
            let format = gate_up_prepared_format(selection, dims.kind)?;
            launch_cached_prepared(context, matrix, prepared, output, format)
        }
        None => launch_cached_projection(context, dims, matrix, activation.buffer, output),
    })
}
// Fixed 640-value projection lifecycle shared by the cached artifact path and
// its real-driver component fixture. Readback admission precedes the next op.
pub(super) fn project_retained_gate_up<'ctx>(
    context: &'ctx Context<'_>,
    project: impl FnOnce(&mut DeviceBuffer<'ctx>) -> Result<()>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut output = context.allocate(FF * 4).map_err(driver_error)?;
    let result = project(&mut output).and_then(|()| download_f32(&output, FF).map(|_| ()));
    match result {
        Ok(()) => Ok(output),
        Err(primary) => {
            let _ = output.release();
            Err(primary)
        }
    }
}
/// Attempts every owned release after the last use; primary work/readback
/// failure wins, and any cleanup failure withholds a completed candidate.
fn release_mlp_parts(
    result: Result<Box<[f32]>>,
    gate: DeviceBuffer<'_>,
    up: DeviceBuffer<'_>,
    hidden: DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let gate_close = gate.release().map_err(driver_error);
    let up_close = up.release().map_err(driver_error);
    let hidden_close = hidden.release().map_err(driver_error);
    let values = result?;
    gate_close?;
    up_close?;
    hidden_close?;
    Ok(values)
}
pub(super) fn finish_cached_mlp(
    context: &Context<'_>,
    gate: DeviceBuffer<'_>,
    up: DeviceBuffer<'_>,
    down: impl FnOnce(&DeviceBuffer<'_>) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    let mut hidden = match context.allocate(FF * 4).map_err(driver_error) {
        Ok(hidden) => hidden,
        Err(primary) => {
            let _ = gate.release();
            let _ = up.release();
            return Err(primary);
        }
    };
    let result = (|| {
        // Original arithmetic, including valid saturated negative-gate zero.
        context.moe_swiglu_f32(&gate, &up, &mut hidden).map_err(driver_error)?;
        download_f32(&hidden, FF)?;
        down(&hidden)
    })();
    release_mlp_parts(result, gate, up, hidden)
}
