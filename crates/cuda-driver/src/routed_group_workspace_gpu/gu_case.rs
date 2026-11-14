//! Gate/up case of the grouped workspace component proof: the original path first, then the workspace.

use super::{
    Context, DeviceBuffer, Error, MmqWeights, ProofCase, Report, Result, RoutedFormat, RoutedGateUpQ8,
    RoutedGroupWorkspace, Subject, TABLE_BYTES, combine, compare, dual_format, read, refused, upload, values, weights,
};

/// The owners of one gate/up case besides the inputs, released together after the run.
#[derive(Default)]
struct GuOwners<'a> {
    matrix: Option<DeviceBuffer<'a>>,
    dual: Option<MmqWeights<'a>>,
    reference: Option<DeviceBuffer<'a>>,
    output: Option<DeviceBuffer<'a>>,
}
/// The matrix, the original product and the workspace product of a gate/up case.
struct GuIo<'b, 'a> {
    matrix: &'b DeviceBuffer<'a>,
    reference: &'b mut DeviceBuffer<'a>,
    output: &'b mut DeviceBuffer<'a>,
}
impl<'a> GuOwners<'a> {
    /// The original and workspace products of a case.
    fn allocate_products(&mut self, context: &'a Context<'_>, total: usize) -> Result<()> {
        self.reference = Some(context.allocate(total * 2560)?);
        self.output = Some(context.allocate(total * 2560)?);
        Ok(())
    }
    /// The owners as the buffers of a case, and the dual-format weights when there are any.
    fn split(&mut self) -> Result<(GuIo<'_, 'a>, Option<&MmqWeights<'a>>)> {
        let matrix = self.matrix.as_ref().ok_or(Error::ContextPoisoned)?;
        let reference = self.reference.as_mut().ok_or(Error::ContextPoisoned)?;
        let output = self.output.as_mut().ok_or(Error::ContextPoisoned)?;
        Ok((GuIo { matrix, reference, output }, self.dual.as_ref()))
    }
}
fn release_gu(inputs: Vec<DeviceBuffer<'_>>, owners: GuOwners<'_>) -> Result<()> {
    let mut cleanup = Ok(());
    for input in inputs {
        cleanup = combine(cleanup, input.release());
    }
    for buffer in owners.reference.into_iter().chain(owners.output).chain(owners.matrix) {
        cleanup = combine(cleanup, buffer.release());
    }
    if let Some(owner) = owners.dual {
        cleanup = combine(cleanup, owner.close());
    }
    cleanup
}
pub(super) fn gu_case(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    case: ProofCase,
    report: &mut Report,
) -> Result<()> {
    let mut owners = GuOwners::default();
    let mut inputs = Vec::new();
    let operation = gu_run(context, workspace, (&mut owners, &mut inputs), case, report);
    combine(operation, release_gu(inputs, owners))
}
fn gu_run<'a>(
    context: &'a Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    (owners, inputs): (&mut GuOwners<'a>, &mut Vec<DeviceBuffer<'a>>),
    case: ProofCase,
    report: &mut Report,
) -> Result<()> {
    let ProofCase { format, total, changed } = case;
    let raw = weights(format);
    owners.matrix = Some(upload(context, &raw)?);
    if let Some(kind) = dual_format(format) {
        owners.dual = Some(context.mmq_weights(kind, &raw)?);
    }
    for column in 0..total {
        inputs.push(upload(context, &values(2560, column, changed))?);
    }
    let prepared = inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input)).collect::<Result<Vec<_>>>()?;
    let products = gu_products(Subject { context, workspace }, owners, &prepared, case, report);
    let mut cleanup = Ok(());
    for owner in prepared {
        cleanup = combine(cleanup, owner.close());
    }
    combine(products, cleanup)
}
fn gu_products<'a>(
    subject: Subject<'a, '_, '_, '_>,
    owners: &mut GuOwners<'a>,
    prepared: &[RoutedGateUpQ8<'_>],
    case: ProofCase,
    report: &mut Report,
) -> Result<()> {
    let Subject { context, workspace } = subject;
    let ProofCase { format, total, changed } = case;
    let mut refs: Vec<_> = prepared.iter().collect();
    if changed {
        refs.reverse();
    }
    owners.allocate_products(context, total)?;
    let (mut io, dual) = owners.split()?;
    let allocated = gu_first(Subject { context, workspace }, &mut io, &refs, (format, total), report)?;
    if let Some(dual) = dual {
        compare_dual(workspace, dual, &refs, &mut io, report)?;
    }
    gu_repeat(Subject { context, workspace }, &mut io, &mut refs, (format, allocated), report)?;
    gu_refusals(workspace, &mut io, &refs, format, report)
}
/// The unchanged original raw path completes and the full output is read FIRST; the workspace then agrees.
fn gu_first(
    subject: Subject<'_, '_, '_, '_>,
    io: &mut GuIo<'_, '_>,
    refs: &[&RoutedGateUpQ8<'_>],
    (format, total): (RoutedFormat, usize),
    report: &mut Report,
) -> Result<usize> {
    let Subject { context, workspace } = subject;
    context.project_routed_gate_up_columns(io.matrix, refs, io.reference, format)?;
    let original = read(io.reference)?;
    let allocated = context.allocated_bytes();
    workspace.table.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0xa5; TABLE_BYTES])?;
    workspace.project_gate_up_columns(io.matrix, refs, io.output, format)?;
    compare(&original, &read(io.output)?, report);
    check_table_pointers(workspace, refs, total, report)?;
    Ok(allocated)
}
/// Only the active pointer prefix of the table was written, and it points at the column scratches.
fn check_table_pointers(
    workspace: &RoutedGroupWorkspace<'_>,
    refs: &[&RoutedGateUpQ8<'_>],
    total: usize,
    report: &mut Report,
) -> Result<()> {
    let table = read(workspace.table.as_ref().ok_or(Error::ContextPoisoned)?)?;
    report.witness_errors += usize::from(table[total * 8..].iter().any(|b| *b != 0xa5));
    for (pointer, owner) in table[..total * 8].as_chunks::<8>().0.iter().zip(refs) {
        let scratch = owner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        report.witness_errors +=
            usize::from(u64::from_le_bytes(*pointer) != scratch.handle.ok_or(Error::ContextPoisoned)?.qwen_address());
    }
    Ok(())
}
fn compare_dual(
    workspace: &mut RoutedGroupWorkspace<'_>,
    dual: &MmqWeights<'_>,
    refs: &[&RoutedGateUpQ8<'_>],
    io: &mut GuIo<'_, '_>,
    report: &mut Report,
) -> Result<()> {
    dual.native_gate_up_columns(refs, io.reference)?;
    let original = read(io.reference)?;
    dual.native_gate_up_columns_in(workspace, refs, io.output)?;
    compare(&original, &read(io.output)?, report);
    Ok(())
}
/// The active pointer prefix must be completely overwritten on repeat.
fn gu_repeat(
    subject: Subject<'_, '_, '_, '_>,
    io: &mut GuIo<'_, '_>,
    refs: &mut [&RoutedGateUpQ8<'_>],
    (format, allocated): (RoutedFormat, usize),
    report: &mut Report,
) -> Result<()> {
    let Subject { context, workspace } = subject;
    refs.reverse();
    context.project_routed_gate_up_columns(io.matrix, refs, io.reference, format)?;
    let original = read(io.reference)?;
    workspace.project_gate_up_columns(io.matrix, refs, io.output, format)?;
    compare(&original, &read(io.output)?, report);
    report.resets += 1;
    report.witness_errors += usize::from(context.allocated_bytes() != allocated || workspace.is_failed());
    Ok(())
}
/// No columns, too many columns and a down format are refused and leave the output untouched.
fn gu_refusals(
    workspace: &mut RoutedGroupWorkspace<'_>,
    io: &mut GuIo<'_, '_>,
    refs: &[&RoutedGateUpQ8<'_>],
    format: RoutedFormat,
    report: &mut Report,
) -> Result<()> {
    let saved = read(io.output)?;
    refused(workspace.project_gate_up_columns(io.matrix, &[], io.output, format), report)?;
    let excess = vec![refs[0]; 65];
    refused(workspace.project_gate_up_columns(io.matrix, &excess, io.output, format), report)?;
    refused(workspace.project_gate_up_columns(io.matrix, refs, io.output, RoutedFormat::Q2_0), report)?;
    report.witness_errors += usize::from(read(io.output)? != saved || workspace.is_failed());
    Ok(())
}
