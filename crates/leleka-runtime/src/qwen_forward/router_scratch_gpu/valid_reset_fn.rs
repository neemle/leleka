//! Moved out of the parent module by STRA-338: fn valid_reset, fn numeric.

#[allow(unused_imports)]
use super::*;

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

pub(super) fn numeric<'ctx>(
    context: &'ctx Context<'ctx>,
    foreign_context: &Context<'_>,
    report: &mut Report,
) -> Result<()> {
    let mut buffers: [Option<DeviceBuffer<'ctx>>; 2] = std::array::from_fn(|_| None);
    let mut foreign = None;
    let mut workspace = None;
    let operation: Result<()> = (|| {
        buffers[0] = Some(context.allocate(MATRIX_BYTES).map_err(map_driver_error)?);
        buffers[1] = Some(
            context
                .allocate(MATRIX_BYTES - 2)
                .map_err(map_driver_error)?,
        );
        foreign = Some(
            foreign_context
                .allocate(MATRIX_BYTES)
                .map_err(map_driver_error)?,
        );
        let baseline = matrix_bytes();
        let [matrix, short] = &mut buffers;
        let matrix = matrix.as_mut().ok_or(Error::IdentityMismatch)?;
        let short = short.as_ref().ok_or(Error::IdentityMismatch)?;
        matrix.copy_from(&baseline).map_err(map_driver_error)?;
        foreign
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from(&baseline)
            .map_err(map_driver_error)?;
        let before = context.allocated_bytes();
        workspace = Some(RouterBuffers::new(context, Rc::new(Cell::new(false)))?);
        report.guard(context.allocated_bytes() == before + ROUTER_BYTES);
        let workspace = workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        for (slot, extent) in workspace.slots.iter().zip(EXTENTS) {
            report.guard(slot.as_ref().is_some_and(|b| b.len() == extent));
        }
        let inputs: [Vec<f32>; 4] = std::array::from_fn(activation);
        let mut expected = Vec::new();
        // All four independent original producer products exist before candidate work.
        for values in &inputs {
            expected.push(original(context, matrix, values)?);
        }
        report.guard(expected[2].1 == std::array::from_fn(|i| i as i32));
        report.ties += 1;
        let charged = context.allocated_bytes();
        for arm in [0, 1, 2, 3, 0] {
            let actual = candidate(workspace, matrix, &inputs[arm])?;
            report.compare(&expected[arm], &actual);
            report.guard(context.allocated_bytes() == charged);
        }
        // Change the last matrix row, independently capture it, then restore and repeat.
        let mut changed = baseline.clone();
        for half in changed[MATRIX_BYTES - 5120..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
        {
            *half = 0x3f80u16.to_le_bytes();
        }
        matrix.copy_from(&changed).map_err(map_driver_error)?;
        let changed_input = vec![1.0; 2560];
        let changed_expected = original(context, matrix, &changed_input)?;
        let changed_actual = candidate(workspace, matrix, &changed_input)?;
        report.compare(&changed_expected, &changed_actual);
        report.guard(changed_expected.1[0] == 511);
        matrix.copy_from(&baseline).map_err(map_driver_error)?;
        valid_reset(workspace, matrix, &inputs[0], context, report)?;

        // Prewrite host/whole-extent refusal preserves every retained slot byte.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = inputs[0].clone();
            values[2559] = bad;
            let old = original_project(context, matrix, &values).err();
            let before = snapshot(workspace)?;
            let actual = workspace.project(matrix, &values).err();
            report.guard(
                old == Some(Error::NonFinite) && actual == old && snapshot(workspace)? == before,
            );
            valid_reset(workspace, matrix, &inputs[0], context, report)?;
            let mut logits = expected[0].0;
            logits[511] = bad;
            let old = original_route(context, &logits).err();
            let before = snapshot(workspace)?;
            let actual = workspace.route(&logits).err();
            report.guard(
                old == Some(Error::NonFinite) && actual == old && snapshot(workspace)? == before,
            );
            valid_reset(workspace, matrix, &inputs[0], context, report)?;
        }
        for values in [&inputs[0][..2559], &inputs[0][..0]] {
            let old = original_project(context, matrix, values).err();
            let before = snapshot(workspace)?;
            let actual = workspace.project(matrix, values).err();
            report.guard(
                old == Some(Error::InvalidDimension)
                    && actual == old
                    && snapshot(workspace)? == before,
            );
        }
        let old = original_project(context, short, &inputs[0]).err();
        let before = snapshot(workspace)?;
        let actual = workspace.project(short, &inputs[0]).err();
        report.guard(
            old == Some(Error::InvalidDimension) && actual == old && snapshot(workspace)? == before,
        );

        // Actual late projection NaN/Inf is detected by full512 readback, then reset.
        for half in [0x7fc1u16, 0x7f80u16, 0xff80u16] {
            let mut poisoned = baseline.clone();
            poisoned[MATRIX_BYTES - 2..].copy_from_slice(&half.to_le_bytes());
            matrix.copy_from(&poisoned).map_err(map_driver_error)?;
            let mut values = inputs[0].clone();
            values[2559] = 1.0;
            let old = original_project(context, matrix, &values).err();
            let actual = workspace.project(matrix, &values).err();
            report.guard(old == Some(Error::NonFinite) && actual == old);
            healthy(workspace, context, report);
            matrix.copy_from(&baseline).map_err(map_driver_error)?;
            valid_reset(workspace, matrix, &inputs[0], context, report)?;
        }
        // Genuine foreign matrix: driver's refusal may follow scratch input upload.
        // Do not assert nonexistent prewrite provenance or fabricate a model owner.
        let foreign_matrix = foreign.as_ref().ok_or(Error::IdentityMismatch)?;
        let old = original_project(context, foreign_matrix, &inputs[0]).err();
        let actual = workspace.project(foreign_matrix, &inputs[0]).err();
        report.guard(old == Some(Error::IdentityMismatch) && actual == old);
        healthy(workspace, context, report);
        valid_reset(workspace, matrix, &inputs[0], context, report)?;
        report.guard(context.allocated_bytes() == charged);
        let before = context.allocated_bytes();
        report.guard(RouterBuffers::new(context, Rc::new(Cell::new(true))).is_err());
        report.guard(context.allocated_bytes() == before);
        Ok(())
    })();
    let mut primary_cleanup = None;
    if let Some(owner) = workspace.take() {
        if let Err(error) = owner.close() {
            primary_cleanup = Some(error);
        }
    }
    if let Err(error) = close_all(&mut buffers) {
        primary_cleanup.get_or_insert(error);
    }
    if let Some(buffer) = foreign.take() {
        if let Err(error) = buffer.release() {
            primary_cleanup.get_or_insert(map_driver_error(error));
        }
    }
    drop(workspace);
    drop(foreign);
    drop(buffers);
    finish(operation, primary_cleanup.map_or(Ok(()), Err))
}
