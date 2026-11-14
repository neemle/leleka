//! Down case of the grouped workspace component proof: the original path first, then the workspace.

use super::{
    Context, DeviceBuffer, DownColumns, Error, MmqWeights, ProofCase, Q8_BYTES, Report, Result, RoutedDownShape,
    RoutedFormat, RoutedGroupWorkspace, combine, compare, dual_format, read, refused, upload, values, weights,
};

/// The owners of one down case, released together after the run.
#[derive(Default)]
struct DownOwners<'a> {
    matrix: Option<DeviceBuffer<'a>>,
    dual: Option<MmqWeights<'a>>,
    hidden: Option<DeviceBuffer<'a>>,
    reference: Option<DeviceBuffer<'a>>,
    output: Option<DeviceBuffer<'a>>,
}
/// The buffers and geometry of a down case.
struct DownIo<'b, 'a> {
    matrix: &'b DeviceBuffer<'a>,
    hidden: &'b mut DeviceBuffer<'a>,
    reference: &'b mut DeviceBuffer<'a>,
    output: &'b mut DeviceBuffer<'a>,
    total: usize,
    format: RoutedFormat,
}
impl DownIo<'_, '_> {
    /// The column count and format of this case as a down projection shape.
    fn down_shape(&self) -> RoutedDownShape {
        RoutedDownShape { columns: self.total, format: self.format }
    }
}
impl<'a> DownOwners<'a> {
    /// The owners as the buffers of a case, and the dual-format weights.
    fn split(&mut self, total: usize, format: RoutedFormat) -> Result<(DownIo<'_, 'a>, &MmqWeights<'a>)> {
        let matrix = self.matrix.as_ref().ok_or(Error::ContextPoisoned)?;
        let hidden = self.hidden.as_mut().ok_or(Error::ContextPoisoned)?;
        let reference = self.reference.as_mut().ok_or(Error::ContextPoisoned)?;
        let output = self.output.as_mut().ok_or(Error::ContextPoisoned)?;
        let dual = self.dual.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok((DownIo { matrix, hidden, reference, output, total, format }, dual))
    }
}
fn release_down(owners: DownOwners<'_>) -> Result<()> {
    let mut cleanup = Ok(());
    for buffer in owners.reference.into_iter().chain(owners.output).chain(owners.hidden).chain(owners.matrix) {
        cleanup = combine(cleanup, buffer.release());
    }
    if let Some(owner) = owners.dual {
        cleanup = combine(cleanup, owner.close());
    }
    cleanup
}
pub(super) fn down_case(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    case: ProofCase,
    report: &mut Report,
) -> Result<()> {
    let mut owners = DownOwners::default();
    let operation = down_run(context, workspace, &mut owners, (case.format, case.total, case.changed), report);
    combine(operation, release_down(owners))
}
/// Upload the matrix and the hidden rows and allocate the products; the hidden rows as uploaded.
fn down_alloc<'a>(
    context: &'a Context<'_>,
    owners: &mut DownOwners<'a>,
    (format, total, changed): (RoutedFormat, usize, bool),
) -> Result<Vec<u8>> {
    let raw = weights(format);
    owners.matrix = Some(upload(context, &raw)?);
    owners.dual = Some(context.mmq_weights(dual_format(format).ok_or(Error::UnsupportedProjection)?, &raw)?);
    let mut valid = Vec::new();
    for column in 0..total {
        valid.extend_from_slice(&values(640, column, changed));
    }
    owners.hidden = Some(upload(context, &valid)?);
    owners.reference = Some(context.allocate(total * 10240)?);
    owners.output = Some(context.allocate(total * 10240)?);
    Ok(valid)
}
fn down_run<'a>(
    context: &'a Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    owners: &mut DownOwners<'a>,
    (format, total, changed): (RoutedFormat, usize, bool),
    report: &mut Report,
) -> Result<()> {
    let valid = down_alloc(context, owners, (format, total, changed))?;
    let (mut io, dual) = owners.split(total, format)?;
    let allocated = down_first(context, workspace, &mut io, report)?;
    compare_dual_down(workspace, dual, &mut io, report)?;
    // Genuine active T5/max geometry for numerical faults, not extent refusal.
    for bits in [0x7fc0_0001u32, 0x7f80_0000, 0xff80_0000] {
        down_fault(context, workspace, &mut io, (bits, &valid), report)?;
        down_recover(context, workspace, &mut io, &valid, report)?;
    }
    down_refusals(context, workspace, &mut io, allocated, report)
}
/// The unchanged original path completes and the full output is read FIRST; the workspace then agrees, and only
/// the active scratch prefix was written and the status was reset.
fn down_first(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    io: &mut DownIo<'_, '_>,
    report: &mut Report,
) -> Result<usize> {
    context.project_routed_down_columns(
        io.matrix,
        io.hidden,
        io.reference,
        DownColumns { total: io.total, format: io.format },
    )?;
    let original = read(io.reference)?;
    let allocated = context.allocated_bytes();
    workspace.q8.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0xa5; Q8_BYTES])?;
    workspace.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&u32::MAX.to_le_bytes())?;
    workspace.project_down_columns(io.matrix, io.hidden, io.output, io.down_shape())?;
    compare(&original, &read(io.output)?, report);
    scratch_witnesses(workspace, io.total, report)?;
    Ok(allocated)
}
/// Only the active scratch prefix was written and the status was reset.
fn scratch_witnesses(workspace: &RoutedGroupWorkspace<'_>, total: usize, report: &mut Report) -> Result<()> {
    let q8 = read(workspace.q8.as_ref().ok_or(Error::ContextPoisoned)?)?;
    report.witness_errors += usize::from(q8[total * 720..].iter().any(|b| *b != 0xa5));
    report.witness_errors += usize::from(read(workspace.status.as_ref().ok_or(Error::ContextPoisoned)?)? != [0; 4]);
    Ok(())
}
fn compare_dual_down(
    workspace: &mut RoutedGroupWorkspace<'_>,
    dual: &MmqWeights<'_>,
    io: &mut DownIo<'_, '_>,
    report: &mut Report,
) -> Result<()> {
    dual.native_down_columns(io.hidden, io.total as u32, io.reference)?;
    let original = read(io.reference)?;
    dual.native_down_columns_in(workspace, io.hidden, io.total as u32, io.output)?;
    compare(&original, &read(io.output)?, report);
    Ok(())
}
/// A nonfinite activation word is refused by the original path and by the workspace alike, and leaves the output
/// untouched.
fn down_fault(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    io: &mut DownIo<'_, '_>,
    (bits, valid): (u32, &[u8]),
    report: &mut Report,
) -> Result<()> {
    io.hidden.copy_from_range(valid.len() - 4, &bits.to_le_bytes())?;
    let before = read(io.output)?;
    let old = context.project_routed_down_columns(
        io.matrix,
        io.hidden,
        io.reference,
        DownColumns { total: io.total, format: io.format },
    );
    let new = workspace.project_down_columns(io.matrix, io.hidden, io.output, io.down_shape());
    report.guards += 1;
    report.refusals +=
        usize::from(matches!(&old, Err(Error::InvalidQ8Activation)) && matches!(&new, Err(Error::InvalidQ8Activation)));
    if !matches!(&old, Err(Error::InvalidQ8Activation)) {
        old?;
    }
    if !matches!(&new, Err(Error::InvalidQ8Activation)) {
        new?;
    }
    report.witness_errors += usize::from(read(io.output)? != before || workspace.is_failed());
    Ok(())
}
/// A valid rewrite of the hidden rows recovers: both paths agree again.
fn down_recover(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    io: &mut DownIo<'_, '_>,
    valid: &[u8],
    report: &mut Report,
) -> Result<()> {
    io.hidden.copy_from(valid)?;
    context.project_routed_down_columns(
        io.matrix,
        io.hidden,
        io.reference,
        DownColumns { total: io.total, format: io.format },
    )?;
    let original = read(io.reference)?;
    workspace.project_down_columns(io.matrix, io.hidden, io.output, io.down_shape())?;
    compare(&original, &read(io.output)?, report);
    report.resets += 1;
    Ok(())
}
/// Wrong row counts and a gate/up format are refused; nothing was allocated and the workspace is healthy.
fn down_refusals(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    io: &mut DownIo<'_, '_>,
    allocated: usize,
    report: &mut Report,
) -> Result<()> {
    for count in [0, 65, usize::MAX] {
        refused(
            workspace.project_down_columns(
                io.matrix,
                io.hidden,
                io.output,
                RoutedDownShape { columns: count, format: io.format },
            ),
            report,
        )?;
    }
    refused(
        workspace.project_down_columns(
            io.matrix,
            io.hidden,
            io.output,
            RoutedDownShape { columns: io.total, format: RoutedFormat::IQ3_S },
        ),
        report,
    )?;
    report.witness_errors += usize::from(context.allocated_bytes() != allocated || workspace.is_failed());
    Ok(())
}
