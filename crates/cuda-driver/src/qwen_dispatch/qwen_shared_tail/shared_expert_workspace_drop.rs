//! Drop of the shared-expert workspace plus the helpers that queue its work: status-word spans, finite guards,
//! quantize-and-project commands and the stage arbitration that maps a status word to a refusal.

use super::{
    Command, Context, Error, Pair, ProjectionSpec, ProjectionStyle, Result, STAGES, SharedExpertWorkspace,
    SharedTailRefusal, ffi, projection_ranges, projection_shape,
};

impl Drop for SharedExpertWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
pub(super) fn status_spans(status: ffi::BufferHandle) -> Result<[ffi::BufferHandle; 12]> {
    let mut result = [status; 12];
    for (i, slot) in result.iter_mut().enumerate() {
        *slot = status.checked_subspan(48, i * 4, 4)?;
    }
    Ok(result)
}
pub(super) fn first_refusal(status: [u32; 12], scalar: f32) -> Option<(SharedTailRefusal, &'static str)> {
    for i in 0..12 {
        if status[i] != 0 {
            return Some((
                if matches!(i, 0 | 2 | 5) {
                    SharedTailRefusal::InvalidQ8Activation
                } else {
                    SharedTailRefusal::NonFinite
                },
                STAGES[i],
            ));
        }
        if i == 7 && (!scalar.is_finite() || !(0.0..=1.0).contains(&scalar)) {
            return Some((SharedTailRefusal::InvalidScalar, STAGES[i]));
        }
    }
    None
}
pub(super) fn append_finite(
    commands: &mut Vec<Command>,
    function: ffi::FunctionHandle,
    source: ffi::BufferHandle,
    status: ffi::BufferHandle,
    words: u32,
) {
    commands.push(Command::Guard(function, words, ffi::MmqResidentArguments::finite(source, status, 0, words, 0)));
}
/// The rows and columns of one shared-tail projection.
#[derive(Clone, Copy)]
pub(super) struct ProjectionDims {
    pub(super) rows: usize,
    pub(super) columns: usize,
}
/// The quantized-input scratch a projection works in and the status word its quantization writes.
#[derive(Clone, Copy)]
pub(super) struct ProjectionScratch {
    pub(super) quantized: ffi::BufferHandle,
    pub(super) status: ffi::BufferHandle,
}
/// Records the quantization and the projection of `handles` (weights, input, output) with the given scratch.
pub(super) fn append_projection(
    commands: &mut Vec<Command>,
    kernels: Pair,
    handles: [ffi::BufferHandle; 3],
    scratch: ProjectionScratch,
    dims: ProjectionDims,
) -> Result<()> {
    let ProjectionScratch { quantized: scratch, status } = scratch;
    let ProjectionDims { rows, columns } = dims;
    let (quant_grid, projection_grid, scratch_bytes) = projection_numbers(kernels.style, handles, rows, columns)?;
    scratch.validate_projection_extent(scratch_bytes, 4)?;
    status.validate_projection_extent(4, 4)?;
    commands.push(Command::Quant(
        kernels.quant,
        quant_grid,
        ffi::Q8QuantizeArguments::new(handles[1], scratch, status, columns as u32),
    ));
    push_project(commands, kernels, projection_grid, (handles, scratch), (rows as u32, columns as u32));
    Ok(())
}
/// The projection launch of the style's kernel.
fn push_project(
    commands: &mut Vec<Command>,
    kernels: Pair,
    grid: u32,
    (handles, scratch): ([ffi::BufferHandle; 3], ffi::BufferHandle),
    (rows, columns): (u32, u32),
) {
    commands.push(match kernels.style {
        ProjectionStyle::Common(_) => Command::Common(
            kernels.project,
            grid,
            ffi::ProjectionArguments::new(handles[0], scratch, handles[2], rows, columns),
        ),
        ProjectionStyle::Q5 => Command::Q5(
            kernels.project,
            grid,
            ffi::Q5ProjectionArguments::new(handles[0], scratch, handles[2], rows, columns),
        ),
        ProjectionStyle::Q6 => Command::Q6(
            kernels.project,
            grid,
            ffi::Q6ProjectionArguments::new(handles[0], scratch, handles[2], rows, columns),
        ),
    });
}
/// The quantize grid, projection grid and scratch bytes of a projection of this style.
fn projection_numbers(
    style: ProjectionStyle,
    handles: [ffi::BufferHandle; 3],
    rows: usize,
    columns: usize,
) -> Result<(u32, u32, usize)> {
    Ok(match style {
        ProjectionStyle::Common(kind) => {
            let shape = projection_shape(ProjectionSpec { kind, rows, columns })?;
            projection_ranges(kind, &shape, handles)?;
            (shape.quant_grid, shape.projection_grid, shape.scratch_bytes)
        }
        ProjectionStyle::Q5 => {
            let s = crate::q5_k_shape(rows, columns)?;
            (s.quant_grid, s.projection_grid, s.scratch_bytes)
        }
        ProjectionStyle::Q6 => {
            let s = crate::q6_k_shape(rows, columns)?;
            (s.quant_grid, s.projection_grid, s.scratch_bytes)
        }
    })
}
impl Command {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Guard(f, grid, a) => api.launch_mmq_resident(*f, *grid, a),
            Self::Quant(f, grid, a) => api.launch_q8_quantize(*f, *grid, a),
            Self::Common(f, grid, a) => api.launch_projection(*f, *grid, a),
            Self::Q5(f, grid, a) => api.launch_q5_projection(*f, *grid, a),
            Self::Q6(f, grid, a) => api.launch_q6_projection(*f, *grid, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}
