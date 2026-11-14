//! Output projection of the draft attention: the 6144 gated attention values to 2560 through the Q8_0 matrix.
//! It reads the retained gated device buffer directly, reserving the same output and quantizer room as the original
//! upload-based path.

use super::{
    Context, DenseFormat, DeviceBuffer, Error, ProjectionKind, ProjectionSpec, Result, allocate, download,
    driver_error, preflight,
};

const ROWS: usize = 2560;
const COLUMNS: usize = 6144;

fn project_gated(
    context: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    y: &mut DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    context
        .project_q8_1(
            weights,
            activation,
            y,
            ProjectionSpec { rows: ROWS, columns: COLUMNS, kind: ProjectionKind::Dense(DenseFormat::Q8_0) },
        )
        .map_err(driver_error)?;
    download(y, ROWS)
}

pub(in super::super) fn project_attention_out_numeric(
    context: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    input: &super::super::mtp_attention::RetainedGated<'_>,
) -> Result<Box<[f32]>> {
    let activation = input.buffer(context)?;
    // Activation is already charged by Context. Reserve the same remaining
    // output/quantizer/status increment as the original upload-based path.
    preflight(context, ROWS * 4 + COLUMNS / 32 * 36 + 4)?;
    let mut y = allocate(context, ROWS)?;
    let result = project_gated(context, weights, activation, &mut y);
    if result.as_ref().is_err_and(|e| *e == Error::CudaExecution) {
        input.failure_flag().set(true);
    }
    let cleanup = y.release().map_err(driver_error);
    if cleanup.is_err() {
        input.failure_flag().set(true);
    }
    let output = result?;
    cleanup?;
    Ok(output)
}
