//! The uncached GR read: upload the weights (unless resident), run norm, down projection, SiLU, up gates and the
//! inject coefficients on a fresh workspace, read them back and release everything before publishing.

use super::{
    Context, DeviceBuffer, Error, GrPhase, GrWeights, ReadCandidate, Result, diagnose, diagnose_extrema, download_f32,
    driver_error, upload_bf16, upload_f32,
};

pub(super) fn read_cuda(
    context: &Context<'_>,
    weights: &GrWeights,
    streams: &[f32],
    final_mix: bool,
    resident: Option<[Option<&DeviceBuffer<'_>>; 4]>,
) -> Result<ReadCandidate> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
    let residual = upload_f32(context, streams)?;
    let owned = OwnedReadWeights::upload(context, weights, resident.is_none())?;
    let (gamma, down_weights, up_weights) = owned.select(resident)?;
    let mut work = ReadWork::allocate(context)?;
    let xn_values = work.norm_down_silu(context, (&residual, gamma, down_weights), weights.epsilon())?;
    let mixed_values = work.up_gates(context, up_weights, final_mix)?;
    let inject_values = read_inject(context, weights, (final_mix, resident), (&work.xn, &xn_values))?;
    drop(xn_values);
    // Successful publication includes confirmed explicit resource teardown.
    work.release(residual)?;
    owned.release()?;
    Ok(ReadCandidate { mixed: mixed_values, inject: inject_values })
}

// The weight matrices uploaded for this read when no resident copy exists.
struct OwnedReadWeights<'c> {
    gamma: Option<DeviceBuffer<'c>>,
    down: Option<DeviceBuffer<'c>>,
    up: Option<DeviceBuffer<'c>>,
}
impl<'c> OwnedReadWeights<'c> {
    fn upload(context: &'c Context<'_>, weights: &GrWeights, upload: bool) -> Result<Self> {
        let gamma = if upload { Some(upload_f32(context, weights.norm())?) } else { None };
        let down = if upload { Some(upload_bf16(context, weights.down())?) } else { None };
        let up = if upload { Some(upload_bf16(context, weights.up())?) } else { None };
        Ok(Self { gamma, down, up })
    }
    // The resident matrix when there is one, else the uploaded copy.
    fn select<'a>(
        &'a self,
        resident: Option<[Option<&'a DeviceBuffer<'a>>; 4]>,
    ) -> Result<(&'a DeviceBuffer<'a>, &'a DeviceBuffer<'a>, &'a DeviceBuffer<'a>)> {
        let gamma = resident.and_then(|v| v[0]).or(self.gamma.as_ref()).ok_or(Error::IdentityMismatch)?;
        let down = resident.and_then(|v| v[1]).or(self.down.as_ref()).ok_or(Error::IdentityMismatch)?;
        let up = resident.and_then(|v| v[2]).or(self.up.as_ref()).ok_or(Error::IdentityMismatch)?;
        Ok((gamma, down, up))
    }
    fn release(self) -> Result<()> {
        for v in [self.gamma, self.down, self.up].into_iter().flatten() {
            v.release().map_err(driver_error)?;
        }
        Ok(())
    }
}

// The six device outputs of the read chain.
struct ReadWork<'c> {
    xn: DeviceBuffer<'c>,
    down: DeviceBuffer<'c>,
    activated: DeviceBuffer<'c>,
    gates: DeviceBuffer<'c>,
    products: DeviceBuffer<'c>,
    mixed: DeviceBuffer<'c>,
}
impl<'c> ReadWork<'c> {
    fn allocate(context: &'c Context<'_>) -> Result<Self> {
        let xn = context.allocate(40960).map_err(driver_error)?;
        let down = context.allocate(1280).map_err(driver_error)?;
        let activated = context.allocate(1280).map_err(driver_error)?;
        let gates = context.allocate(40960).map_err(driver_error)?;
        let products = context.allocate(40960).map_err(driver_error)?;
        let mixed = context.allocate(10240).map_err(driver_error)?;
        Ok(Self { xn, down, activated, gates, products, mixed })
    }
    // Norm, down projection and the down SiLU; returns the finite host copy of the norm.
    fn norm_down_silu(
        &mut self,
        context: &Context<'_>,
        (residual, gamma, down_weights): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
        epsilon: f32,
    ) -> Result<Box<[f32]>> {
        diagnose(GrPhase::Norm, context.gr_norm_f32(residual, gamma, epsilon, &mut self.xn).map_err(driver_error))?;
        let xn_values = diagnose(GrPhase::Norm, download_f32(&self.xn, 10240))?;
        diagnose(
            GrPhase::Down,
            context.gr_down_projection_bf16_f32(down_weights, &self.xn, &mut self.down).map_err(driver_error),
        )?;
        let down_values = diagnose(GrPhase::Down, download_f32(&self.down, 320))?;
        diagnose_extrema(
            GrPhase::Silu,
            context.gr_down_silu_hc_f32(&self.down, &mut self.activated).map_err(driver_error),
            &down_values,
        )?;
        diagnose_extrema(GrPhase::Silu, download_f32(&self.activated, 320), &down_values)?;
        Ok(xn_values)
    }
    // The up projection and the gate products; the finite gate host copy bounds the diagnostics. Returns the finite
    // host copy of the mixed values.
    fn up_gates(
        &mut self,
        context: &Context<'_>,
        up_weights: &DeviceBuffer<'_>,
        final_mix: bool,
    ) -> Result<Box<[f32]>> {
        diagnose(
            GrPhase::Up,
            context.gr_up_projection_bf16_f32(up_weights, &self.activated, &mut self.gates).map_err(driver_error),
        )?;
        let gate_values = diagnose(GrPhase::Up, download_f32(&self.gates, 10240))?;
        let products = if final_mix {
            context.gr_gate_mean_final_unfused_f32(&self.xn, &self.gates, &mut self.products, &mut self.mixed)
        } else {
            context.gr_gate_mean_layer_fused_f32(&self.xn, &self.gates, &mut self.products, &mut self.mixed)
        };
        diagnose_extrema(GrPhase::GateProducts, products.map_err(driver_error), &gate_values)?;
        diagnose_extrema(GrPhase::GateProducts, download_f32(&self.products, 10240), &gate_values)?;
        diagnose(GrPhase::GateMixed, download_f32(&self.mixed, 2560))
    }
    fn release(self, residual: DeviceBuffer<'c>) -> Result<()> {
        for buffer in [self.mixed, self.products, self.gates, self.activated, self.down, self.xn, residual] {
            buffer.release().map_err(driver_error)?;
        }
        Ok(())
    }
}

// The inject projection of a layer read; `None` when the weights carry no inject matrix.
fn read_inject(
    context: &Context<'_>,
    weights: &GrWeights,
    (final_mix, resident): (bool, Option<[Option<&DeviceBuffer<'_>>; 4]>),
    (xn, xn_values): (&DeviceBuffer<'_>, &[f32]),
) -> Result<Option<[f32; 4]>> {
    let Some(values) = weights.inject() else {
        return Ok(None);
    };
    if final_mix {
        return Err(Error::IdentityMismatch);
    }
    let owned = if resident.is_none() { Some(upload_bf16(context, values)?) } else { None };
    let matrix = resident.and_then(|v| v[3]).or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let result = Some(inject_projection(context, matrix, (xn, xn_values))?);
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(result)
}

// The four inject coefficients projected from the norm; the output buffer is released once they are read.
fn inject_projection(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    (xn, xn_values): (&DeviceBuffer<'_>, &[f32]),
) -> Result<[f32; 4]> {
    let mut output = context.allocate(16).map_err(driver_error)?;
    diagnose_extrema(
        GrPhase::InjectProjection,
        context.gr_inject_projection_bf16_f32(matrix, xn, &mut output).map_err(driver_error),
        xn_values,
    )?;
    let values = diagnose_extrema(GrPhase::InjectProjection, download_f32(&output, 4), xn_values)?;
    let result = values.as_ref().try_into().map_err(|_| Error::InvalidDimension)?;
    output.release().map_err(driver_error)?;
    Ok(result)
}
