//! Moved out of the parent module by STRA-338: fn cached_mlp_down, fn cached_gate_up_scoped.

#[allow(unused_imports)]
use super::*;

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
    if !origin.binding.matches(&binding.identity())
        || !weights.matches(&binding.identity(), origin.identity.layer().get())
    {
        return Err(Error::IdentityMismatch);
    }
    let gate = cached_gate_up_scoped(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Gate,
        activation,
        cache,
        prepared,
        scope,
    )?;
    let up = match cached_gate_up_scoped(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Up,
        activation,
        cache,
        prepared,
        scope,
    ) {
        Ok(up) => up,
        Err(primary) => {
            let _ = gate.close();
            return Err(primary);
        }
    };
    let mut hidden = match scope.allocate(FF * 4) {
        Ok(hidden) => hidden,
        Err(primary) => {
            let _ = gate.close();
            let _ = up.close();
            return Err(primary);
        }
    };
    let result = (|| {
        let swiglu = context
            .moe_swiglu_f32(gate.buffer()?, up.buffer()?, hidden.buffer_mut()?)
            .map_err(driver_error);
        scope.record(&swiglu);
        swiglu?;
        let readback = download_f32(hidden.buffer()?, FF);
        scope.record(&readback);
        readback?;
        cache.validate(binding, context)?;
        let (columns, rows) = weights
            .shape(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        let kind = weights
            .kind(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        if columns != FF || rows != N {
            return Err(Error::InvalidDimension);
        }
        let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
        let numeric_selection = match selection {
            MoeExpertSelection::Routed { slot } => DownSelection::Routed(slot),
            MoeExpertSelection::Shared => DownSelection::Shared,
        };
        scope.project(numeric_selection, |output| {
            launch_cached_projection(
                context,
                kind,
                matrix,
                hidden.buffer()?,
                output,
                rows,
                columns,
            )
        })
    })();
    scope.record(&result);
    let gate_close = gate.close();
    let up_close = up.close();
    let hidden_close = hidden.close();
    let output = result?;
    gate_close?;
    up_close?;
    hidden_close?;
    Ok(ActualDown {
        origin: Rc::clone(origin),
        selection,
        output,
    })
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
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let kind = weights.kind(selection, role).map_err(binding_error)?;
    if !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up) || rows != FF || columns != N {
        return Err(Error::InvalidDimension);
    }
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    let mut output = scope.allocate(FF * 4)?;
    let result = (|| {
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
            launch_cached_prepared(context, matrix, prepared, output.buffer_mut()?, format)?;
        } else {
            launch_cached_projection(
                context,
                kind,
                matrix,
                activation,
                output.buffer_mut()?,
                rows,
                columns,
            )?;
        }
        download_f32(output.buffer()?, FF).map(|_| ())
    })();
    scope.record(&result);
    if let Err(primary) = result {
        let _ = output.close();
        return Err(primary);
    }
    Ok(output)
}
