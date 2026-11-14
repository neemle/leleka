//! Proof that the retained router scratch resets after valid, repeated and refused calls (GPU tests only).
//! Runs the original products first and the candidate over the repeat and reset order; refused inputs (non-finite,
//! wrong dimension, late NaN, foreign matrix, over budget) must leave every retained slot byte untouched.

use super::{
    Cell, Context, DeviceBuffer, EXTENTS, Error, MATRIX_BYTES, ROUTER_BYTES, Rc, Report, Result, RouterBuffers,
    activation, candidate, close_all, finish, healthy, map_driver_error, matrix_bytes, original, original_project,
    original_route, snapshot,
};

pub(super) fn valid_reset(
    workspace: &mut RouterBuffers<'_>,
    matrix: &DeviceBuffer<'_>,
    values: &[f32],
    context: &Context<'_>,
    report: &mut Report,
) -> Result<()> {
    let expected = original(context, matrix, values)?; // ORIGINAL FIRST for every reset.
    let actual = candidate(workspace, matrix, values)?;
    report.compare(&expected, &actual);
    report.resets += 1;
    healthy(workspace, context, report);
    Ok(())
}

type Product = ([f32; 512], [i32; 10], [f32; 10]);

/// The context, workspace and report every proof step shares.
struct Env<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    workspace: &'a mut RouterBuffers<'ctx>,
    report: &'a mut Report,
}
impl Env<'_, '_> {
    fn reset(&mut self, matrix: &DeviceBuffer<'_>, values: &[f32]) -> Result<()> {
        valid_reset(self.workspace, matrix, values, self.context, self.report)
    }
    /// The candidate refuses `values` like the original and leaves every retained slot byte untouched.
    fn project_refused(&mut self, matrix: &DeviceBuffer<'_>, values: &[f32], expect: Error) -> Result<()> {
        let old = original_project(self.context, matrix, values).err();
        let before = snapshot(self.workspace)?;
        let actual = self.workspace.project(matrix, values).err();
        self.report.guard(old == Some(expect) && actual == old && snapshot(self.workspace)? == before);
        Ok(())
    }
    fn route_refused(&mut self, logits: &[f32; 512], expect: Error) -> Result<()> {
        let old = original_route(self.context, logits).err();
        let before = snapshot(self.workspace)?;
        let actual = self.workspace.route(logits).err();
        self.report.guard(old == Some(expect) && actual == old && snapshot(self.workspace)? == before);
        Ok(())
    }
    /// The same refusal, but the driver may refuse after the scratch input upload (no prewrite provenance).
    fn project_refused_late(&mut self, matrix: &DeviceBuffer<'_>, values: &[f32], expect: Error) {
        let old = original_project(self.context, matrix, values).err();
        let actual = self.workspace.project(matrix, values).err();
        self.report.guard(old == Some(expect) && actual == old);
        healthy(self.workspace, self.context, self.report);
    }
}

/// The device buffers a proof run holds; released in the order workspace, matrices, foreign matrix.
struct Held<'ctx, 'f> {
    buffers: [Option<DeviceBuffer<'ctx>>; 2],
    foreign: Option<DeviceBuffer<'f>>,
    workspace: Option<RouterBuffers<'ctx>>,
}
impl Held<'_, '_> {
    fn release(&mut self) -> Result<()> {
        let mut primary_cleanup = None;
        if let Some(owner) = self.workspace.take() {
            if let Err(error) = owner.close() {
                primary_cleanup = Some(error);
            }
        }
        if let Err(error) = close_all(&mut self.buffers) {
            primary_cleanup.get_or_insert(error);
        }
        if let Some(buffer) = self.foreign.take() {
            if let Err(error) = buffer.release() {
                primary_cleanup.get_or_insert(map_driver_error(error));
            }
        }
        primary_cleanup.map_or(Ok(()), Err)
    }
}

struct Proof<'a, 'ctx, 'f> {
    env: Env<'a, 'ctx>,
    matrix: &'a mut DeviceBuffer<'ctx>,
    short: &'a DeviceBuffer<'ctx>,
    foreign: &'a DeviceBuffer<'f>,
    baseline: Vec<u8>,
}
/// The matrix, the short matrix and the foreign matrix are allocated; returns the baseline matrix bytes.
fn stage_buffers<'ctx, 'f>(
    (context, foreign_context): (&'ctx Context<'ctx>, &'f Context<'f>),
    held: &mut Held<'ctx, 'f>,
) -> Result<Vec<u8>> {
    held.buffers[0] = Some(context.allocate(MATRIX_BYTES).map_err(map_driver_error)?);
    held.buffers[1] = Some(context.allocate(MATRIX_BYTES - 2).map_err(map_driver_error)?);
    held.foreign = Some(foreign_context.allocate(MATRIX_BYTES).map_err(map_driver_error)?);
    Ok(matrix_bytes())
}
/// The router workspace is created and its slot extents and the allocation charge are guarded.
fn install_workspace<'ctx>(
    context: &'ctx Context<'ctx>,
    report: &mut Report,
    slot: &mut Option<RouterBuffers<'ctx>>,
) -> Result<()> {
    let before = context.allocated_bytes();
    *slot = Some(RouterBuffers::new(context, Rc::new(Cell::new(false)))?);
    report.guard(context.allocated_bytes() == before + ROUTER_BYTES);
    let workspace = slot.as_ref().ok_or(Error::IdentityMismatch)?;
    for (slot, extent) in workspace.slots.iter().zip(EXTENTS) {
        report.guard(slot.as_ref().is_some_and(|b| b.len() == extent));
    }
    Ok(())
}
fn open_proof<'a, 'ctx, 'f>(
    (context, foreign_context): (&'ctx Context<'ctx>, &'f Context<'f>),
    report: &'a mut Report,
    held: &'a mut Held<'ctx, 'f>,
) -> Result<Proof<'a, 'ctx, 'f>> {
    let baseline = stage_buffers((context, foreign_context), held)?;
    let [matrix, short] = &mut held.buffers;
    let matrix = matrix.as_mut().ok_or(Error::IdentityMismatch)?;
    let short = short.as_ref().ok_or(Error::IdentityMismatch)?;
    matrix.copy_from(&baseline).map_err(map_driver_error)?;
    held.foreign.as_mut().ok_or(Error::IdentityMismatch)?.copy_from(&baseline).map_err(map_driver_error)?;
    install_workspace(context, report, &mut held.workspace)?;
    let workspace = held.workspace.as_mut().ok_or(Error::IdentityMismatch)?;
    let foreign = held.foreign.as_ref().ok_or(Error::IdentityMismatch)?;
    Ok(Proof { env: Env { context, workspace, report }, matrix, short, foreign, baseline })
}
impl Proof<'_, '_, '_> {
    fn run(&mut self) -> Result<()> {
        let inputs: [Vec<f32>; 4] = std::array::from_fn(activation);
        let (expected, charged) = self.arms(&inputs)?;
        self.changed_matrix(&inputs[0])?;
        self.nonfinite(&inputs[0], &expected[0].0)?;
        self.dimension_refusals(&inputs[0])?;
        self.late_poison(&inputs[0])?;
        self.foreign_and_budget(&inputs[0], charged)
    }
    /// The original products of all four inputs, then the candidate over the five-arm repeat/reset order.
    fn arms(&mut self, inputs: &[Vec<f32>; 4]) -> Result<(Vec<Product>, usize)> {
        let mut expected = Vec::new();
        // All four independent original producer products exist before candidate work.
        for values in inputs {
            expected.push(original(self.env.context, self.matrix, values)?);
        }
        self.env.report.guard(expected[2].1 == std::array::from_fn(|i| i as i32));
        self.env.report.ties += 1;
        let charged = self.env.context.allocated_bytes();
        for arm in [0, 1, 2, 3, 0] {
            let actual = candidate(self.env.workspace, self.matrix, &inputs[arm])?;
            self.env.report.compare(&expected[arm], &actual);
            self.env.report.guard(self.env.context.allocated_bytes() == charged);
        }
        Ok((expected, charged))
    }
    /// Change the last matrix row, independently capture it, then restore and repeat.
    fn changed_matrix(&mut self, input: &[f32]) -> Result<()> {
        let mut changed = self.baseline.clone();
        for half in changed[MATRIX_BYTES - 5120..].as_chunks_mut::<2>().0.iter_mut() {
            *half = 0x3f80u16.to_le_bytes();
        }
        self.matrix.copy_from(&changed).map_err(map_driver_error)?;
        let changed_input = vec![1.0; 2560];
        let changed_expected = original(self.env.context, self.matrix, &changed_input)?;
        let changed_actual = candidate(self.env.workspace, self.matrix, &changed_input)?;
        self.env.report.compare(&changed_expected, &changed_actual);
        self.env.report.guard(changed_expected.1[0] == 511);
        self.matrix.copy_from(&self.baseline).map_err(map_driver_error)?;
        self.env.reset(self.matrix, input)
    }
    /// Prewrite host/whole-extent refusal preserves every retained slot byte.
    fn nonfinite(&mut self, input: &[f32], logits: &[f32; 512]) -> Result<()> {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = input.to_vec();
            values[2559] = bad;
            self.env.project_refused(self.matrix, &values, Error::NonFinite)?;
            self.env.reset(self.matrix, input)?;
            let mut logits = *logits;
            logits[511] = bad;
            self.env.route_refused(&logits, Error::NonFinite)?;
            self.env.reset(self.matrix, input)?;
        }
        Ok(())
    }
    fn dimension_refusals(&mut self, input: &[f32]) -> Result<()> {
        for values in [&input[..2559], &input[..0]] {
            self.env.project_refused(self.matrix, values, Error::InvalidDimension)?;
        }
        self.env.project_refused(self.short, input, Error::InvalidDimension)
    }
    /// Actual late projection NaN/Inf is detected by full512 readback, then reset.
    fn late_poison(&mut self, input: &[f32]) -> Result<()> {
        for half in [0x7fc1u16, 0x7f80u16, 0xff80u16] {
            let mut poisoned = self.baseline.clone();
            poisoned[MATRIX_BYTES - 2..].copy_from_slice(&half.to_le_bytes());
            self.matrix.copy_from(&poisoned).map_err(map_driver_error)?;
            let mut values = input.to_vec();
            values[2559] = 1.0;
            self.env.project_refused_late(self.matrix, &values, Error::NonFinite);
            self.matrix.copy_from(&self.baseline).map_err(map_driver_error)?;
            self.env.reset(self.matrix, input)?;
        }
        Ok(())
    }
    fn foreign_and_budget(&mut self, input: &[f32], charged: usize) -> Result<()> {
        // Genuine foreign matrix: driver refusal may follow scratch input upload.
        // Do not assert nonexistent prewrite provenance or fabricate a model owner.
        self.env.project_refused_late(self.foreign, input, Error::IdentityMismatch);
        self.env.reset(self.matrix, input)?;
        let (context, report) = (self.env.context, &mut *self.env.report);
        report.guard(context.allocated_bytes() == charged);
        let before = context.allocated_bytes();
        report.guard(RouterBuffers::new(context, Rc::new(Cell::new(true))).is_err());
        report.guard(context.allocated_bytes() == before);
        Ok(())
    }
}

pub(super) fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    foreign_context: &Context<'_>,
    report: &mut Report,
) -> Result<()> {
    let mut held = Held { buffers: std::array::from_fn(|_| None), foreign: None, workspace: None };
    let operation = open_proof((context, foreign_context), report, &mut held).and_then(|mut proof| proof.run());
    let cleanup = held.release();
    finish(operation, cleanup)
}
