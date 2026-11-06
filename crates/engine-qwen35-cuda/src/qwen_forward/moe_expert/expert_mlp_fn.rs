//! Moved out of the parent module by STRA-338: fn expert_mlp, fn project_cached_gate_up, fn project_retained_gate_up, fn finish_cached_mlp.

#[allow(unused_imports)]
use super::*;

pub(super) fn expert_mlp(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    activation: &DeviceBuffer<'_>,
    mut cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    if let Some(cache) = cache.as_deref_mut() {
        let gate = project_cached_gate_up(
            context,
            binding,
            weights,
            selection,
            MoeMatrixRole::Gate,
            activation,
            cache,
            prepared,
        )?;
        let up = match project_cached_gate_up(
            context,
            binding,
            weights,
            selection,
            MoeMatrixRole::Up,
            activation,
            cache,
            prepared,
        ) {
            Ok(up) => up,
            Err(primary) => {
                let _ = gate.release();
                return Err(primary);
            }
        };
        return finish_cached_mlp(context, gate, up, |hidden| {
            project_matrix(
                context,
                binding,
                weights,
                selection,
                MoeMatrixRole::Down,
                hidden,
                Some(cache),
                None,
            )
        });
    }
    // Genuine uncached diagnostic: keep its original download/reupload chain.
    let gate = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Gate,
        activation,
        cache.as_deref_mut(),
        prepared,
    )?;
    let up = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Up,
        activation,
        cache.as_deref_mut(),
        prepared,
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
        cache,
        None,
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
#[allow(clippy::too_many_arguments)]
pub(super) fn project_cached_gate_up<'ctx>(
    context: &'ctx Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<DeviceBuffer<'ctx>> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let kind = weights.kind(selection, role).map_err(binding_error)?;
    if !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up) || rows != FF || columns != N {
        return Err(Error::InvalidDimension);
    }
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    project_retained_gate_up(context, |output| {
        if let Some(prepared) = prepared {
            if !matches!(selection, MoeExpertSelection::Routed { .. }) {
                return Err(Error::InvalidDimension);
            }
            let format = match kind {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            launch_cached_prepared(context, matrix, prepared, output, format)
        } else {
            launch_cached_projection(context, kind, matrix, activation, output, rows, columns)
        }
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
        context
            .moe_swiglu_f32(&gate, &up, &mut hidden)
            .map_err(driver_error)?;
        download_f32(&hidden, FF)?;
        down(&hidden)
    })();
    // Attempt every owned release after the last use; primary work/readback
    // failure wins, and any cleanup failure withholds a completed candidate.
    let gate_close = gate.release().map_err(driver_error);
    let up_close = up.release().map_err(driver_error);
    let hidden_close = hidden.release().map_err(driver_error);
    let values = result?;
    gate_close?;
    up_close?;
    hidden_close?;
    Ok(values)
}
