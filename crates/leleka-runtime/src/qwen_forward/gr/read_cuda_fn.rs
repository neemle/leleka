//! Moved out of the parent module by STRA-338: fn read_cuda.

#[allow(unused_imports)]
use super::*;


pub(super) fn read_cuda(
    context: &Context<'_>,
    weights: &GrWeights,
    streams: &[f32],
    final_mix: bool,
    resident: Option<[Option<&DeviceBuffer<'_>>; 4]>,
) -> Result<ReadCandidate> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
        crate::qwen_forward::owner_wall_profile::Stage::Gr,
    );
    let residual = upload_f32(context, streams)?;
    let gamma_owned = if resident.is_none() {
        Some(upload_f32(context, weights.norm())?)
    } else {
        None
    };
    let down_owned = if resident.is_none() {
        Some(upload_bf16(context, weights.down())?)
    } else {
        None
    };
    let up_owned = if resident.is_none() {
        Some(upload_bf16(context, weights.up())?)
    } else {
        None
    };
    let gamma = resident
        .and_then(|v| v[0])
        .or(gamma_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let down_weights = resident
        .and_then(|v| v[1])
        .or(down_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let up_weights = resident
        .and_then(|v| v[2])
        .or(up_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let mut xn = context.allocate(40960).map_err(driver_error)?;
    let mut down = context.allocate(1280).map_err(driver_error)?;
    let mut activated = context.allocate(1280).map_err(driver_error)?;
    let mut gates = context.allocate(40960).map_err(driver_error)?;
    let mut products = context.allocate(40960).map_err(driver_error)?;
    let mut mixed = context.allocate(10240).map_err(driver_error)?;
    diagnose(
        GrPhase::Norm,
        context
            .gr_norm_f32(&residual, gamma, weights.epsilon(), &mut xn)
            .map_err(driver_error),
    )?;
    let xn_values = diagnose(GrPhase::Norm, download_f32(&xn, 10240))?;
    diagnose(
        GrPhase::Down,
        context
            .gr_down_projection_bf16_f32(down_weights, &xn, &mut down)
            .map_err(driver_error),
    )?;
    let down_values = diagnose(GrPhase::Down, download_f32(&down, 320))?;
    diagnose_extrema(
        GrPhase::Silu,
        context
            .gr_down_silu_hc_f32(&down, &mut activated)
            .map_err(driver_error),
        &down_values,
    )?;
    diagnose_extrema(GrPhase::Silu, download_f32(&activated, 320), &down_values)?;
    drop(down_values);
    diagnose(
        GrPhase::Up,
        context
            .gr_up_projection_bf16_f32(up_weights, &activated, &mut gates)
            .map_err(driver_error),
    )?;
    let gate_values = diagnose(GrPhase::Up, download_f32(&gates, 10240))?;
    if final_mix {
        diagnose_extrema(
            GrPhase::GateProducts,
            context
                .gr_gate_mean_final_unfused_f32(&xn, &gates, &mut products, &mut mixed)
                .map_err(driver_error),
            &gate_values,
        )?;
    } else {
        diagnose_extrema(
            GrPhase::GateProducts,
            context
                .gr_gate_mean_layer_fused_f32(&xn, &gates, &mut products, &mut mixed)
                .map_err(driver_error),
            &gate_values,
        )?;
    }
    diagnose_extrema(
        GrPhase::GateProducts,
        download_f32(&products, 10240),
        &gate_values,
    )?;
    drop(gate_values);
    let mixed_values = diagnose(GrPhase::GateMixed, download_f32(&mixed, 2560))?;
    let inject_values = if let Some(values) = weights.inject() {
        if final_mix {
            return Err(Error::IdentityMismatch);
        }
        let owned = if resident.is_none() {
            Some(upload_bf16(context, values)?)
        } else {
            None
        };
        let matrix = resident
            .and_then(|v| v[3])
            .or(owned.as_ref())
            .ok_or(Error::IdentityMismatch)?;
        let mut output = context.allocate(16).map_err(driver_error)?;
        diagnose_extrema(
            GrPhase::InjectProjection,
            context
                .gr_inject_projection_bf16_f32(matrix, &xn, &mut output)
                .map_err(driver_error),
            &xn_values,
        )?;
        let values = diagnose_extrema(
            GrPhase::InjectProjection,
            download_f32(&output, 4),
            &xn_values,
        )?;
        let result = Some(
            values
                .as_ref()
                .try_into()
                .map_err(|_| Error::InvalidDimension)?,
        );
        output.release().map_err(driver_error)?;
        if let Some(v) = owned {
            v.release().map_err(driver_error)?;
        }
        result
    } else {
        None
    };
    drop(xn_values);
    // Successful publication includes confirmed explicit resource teardown.
    for buffer in [mixed, products, gates, activated, down, xn, residual] {
        buffer.release().map_err(driver_error)?;
    }
    for v in [gamma_owned, down_owned, up_owned].into_iter().flatten() {
        v.release().map_err(driver_error)?;
    }
    Ok(ReadCandidate {
        mixed: mixed_values,
        inject: inject_values,
    })
}
