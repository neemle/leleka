//! Changed borrowed-table proof only; original grouped calls complete FIRST.
//! No model, source, row or publication certificate, and no timing claim.
use super::*;
const ENABLE: &str = "LELEKA_STRA172_RUN_ROUTED_COLUMNS_LOAN";
#[derive(Default, Debug)]
struct Report {
    products: usize,
    words: usize,
    differences: usize,
    guards: usize,
    refusals: usize,
    witness_errors: usize,
}
fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()),
    }
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
fn raw(format: RoutedFormat, salt: usize) -> Vec<u8> {
    let width = match format {
        RoutedFormat::IQ3_XXS => 98,
        RoutedFormat::IQ2_S => 82,
        RoutedFormat::IQ3_S => 110,
        RoutedFormat::IQ4_XS => 136,
        _ => unreachable!(),
    };
    let mut raw = vec![0; 640 * 10 * width];
    for (row, bytes) in raw.chunks_exact_mut(10 * width).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(width).enumerate() {
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + i * 37 + salt) & 255) as u8;
            }
            bytes[..2].copy_from_slice(&0x1400u16.to_le_bytes());
        }
    }
    raw
}
fn input(column: usize) -> Vec<u8> {
    (0usize..2560)
        .flat_map(|i| {
            let value = if column.is_multiple_of(11) {
                f32::from_bits(if i.is_multiple_of(2) { 0x8000_0000 } else { 0 })
            } else {
                ((i * 13 + column * 7) % 43) as f32 / 16.0 - 1.25
            };
            value.to_le_bytes()
        })
        .collect()
}
fn compare(old: &[u8], actual: &[u8], report: &mut Report) {
    report.products += 1;
    report.witness_errors += usize::from(old.len() != actual.len());
    for (a, b) in old.as_chunks::<4>().0.iter().zip(actual.as_chunks::<4>().0) {
        report.words += 1;
        report.differences += usize::from(a != b);
        report.witness_errors += usize::from(!f32::from_le_bytes(*a).is_finite());
    }
}
fn refuse(result: Result<()>, expected: Error, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(error) if error == expected => {
            report.refusals += 1;
            Ok(())
        }
        Ok(()) => {
            report.witness_errors += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}
fn check_table(loan: &RoutedColumnsLoan<'_, '_, '_, '_>, report: &mut Report) -> Result<()> {
    let table = read(loan.workspace.table.as_ref().ok_or(Error::ContextPoisoned)?)?;
    report.witness_errors += usize::from(!loan.table_uploaded);
    for (word, owner) in table[..loan.columns.len() * 8].as_chunks::<8>().0.iter().zip(loan.columns) {
        let scratch = owner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        report.witness_errors +=
            usize::from(u64::from_le_bytes(*word) != scratch.handle.ok_or(Error::ContextPoisoned)?.qwen_address());
    }
    Ok(())
}
/// The owners of one case besides the inputs, released together after the run.
#[derive(Default)]
struct CaseOwners<'a> {
    gate: Option<DeviceBuffer<'a>>,
    up: Option<DeviceBuffer<'a>>,
    foreign_weight: Option<DeviceBuffer<'a>>,
    original: Option<DeviceBuffer<'a>>,
    output: Option<DeviceBuffer<'a>>,
    short: Option<DeviceBuffer<'a>>,
    dual_gate: Option<MmqWeights<'a>>,
    dual_up: Option<MmqWeights<'a>>,
}
/// The weights and products of one case, with its format and column count.
struct LoanIo<'b, 'a> {
    gate: &'b DeviceBuffer<'a>,
    up: &'b DeviceBuffer<'a>,
    foreign_weight: &'b DeviceBuffer<'a>,
    original: &'b mut DeviceBuffer<'a>,
    output: &'b mut DeviceBuffer<'a>,
    short: &'b mut DeviceBuffer<'a>,
    format: RoutedFormat,
    total: usize,
}
fn release_case(owners: CaseOwners<'_>, inputs: Vec<DeviceBuffer<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for buffer in owners
        .gate
        .into_iter()
        .chain(owners.up)
        .chain(owners.foreign_weight)
        .chain(owners.original)
        .chain(owners.output)
        .chain(owners.short)
        .chain(inputs)
    {
        cleanup = combine(cleanup, buffer.release());
    }
    for owner in owners.dual_gate.into_iter().chain(owners.dual_up) {
        cleanup = combine(cleanup, owner.close());
    }
    cleanup
}
/// The finite flags of a stage are clear and the output equals the original product.
fn verify_stage(
    finite: &mut RoutedStageFiniteGuard<'_>,
    output: &DeviceBuffer<'_>,
    (stage, total): (RoutedFiniteStage, usize),
    (expected, report): (&[u8], &mut Report),
) -> Result<()> {
    report.witness_errors += usize::from(!finite.check_stage(output, stage, total)?);
    compare(expected, &read(output)?, report);
    Ok(())
}
fn case(
    context: &Context<'_>,
    foreign: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    format: RoutedFormat,
    total: usize,
    report: &mut Report,
) -> Result<()> {
    let mut owners = CaseOwners::default();
    let mut inputs = Vec::new();
    let contexts = (context, foreign);
    let operation = case_run(contexts, workspace, finite, (&mut owners, &mut inputs), (format, total), report);
    combine(operation, release_case(owners, inputs))
}
fn case_run<'a>(
    (context, foreign): (&'a Context<'_>, &'a Context<'_>),
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    (owners, inputs): (&mut CaseOwners<'a>, &mut Vec<DeviceBuffer<'a>>),
    (format, total): (RoutedFormat, usize),
    report: &mut Report,
) -> Result<()> {
    let gate_raw = raw(format, 11);
    let up_raw = raw(format, 79);
    owners.gate = Some(upload(context, &gate_raw)?);
    owners.up = Some(upload(context, &up_raw)?);
    owners.foreign_weight = Some(upload(foreign, &gate_raw)?);
    for i in 0..total {
        inputs.push(upload(context, &input(i))?);
    }
    let prepared = inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input)).collect::<Result<Vec<_>>>()?;
    let raws = (&gate_raw[..], &up_raw[..]);
    let operation = case_products(context, workspace, finite, owners, (&prepared, raws), (format, total), report);
    let mut cleanup = Ok(());
    for owner in prepared {
        cleanup = combine(cleanup, owner.close());
    }
    combine(operation, cleanup)
}
fn case_products<'a>(
    context: &'a Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    owners: &mut CaseOwners<'a>,
    (prepared, raws): (&[RoutedGateUpQ8<'_>], (&[u8], &[u8])),
    (format, total): (RoutedFormat, usize),
    report: &mut Report,
) -> Result<()> {
    let mut refs: Vec<_> = prepared.iter().collect();
    owners.allocate_products(context, total)?;
    let (mut io, duals) = owners.split(format, total)?;
    // Original Gate/Up completion and complete finite bytes precede loan.
    let expected = original_pair(context, &mut io, &refs)?;
    let allocated = context.allocated_bytes();
    check_loan(context, workspace, finite, &mut io, &refs, (&expected, allocated), report)?;
    if total == 64 {
        refs.reverse();
        fresh_loan(context, workspace, finite, &mut io, &refs, report)?;
        dual_loan(context, workspace, finite, (duals, &mut io), (&refs, raws), report)?;
    }
    invalid_columns(workspace, &mut io, &prepared[0], report)
}
/// The dual-format weights slots of a case: gate and up.
type DualSlots<'b, 'a> = (&'b mut Option<MmqWeights<'a>>, &'b mut Option<MmqWeights<'a>>);
impl<'a> CaseOwners<'a> {
    /// The original, workspace and short products of a case.
    fn allocate_products(&mut self, context: &'a Context<'_>, total: usize) -> Result<()> {
        self.original = Some(context.allocate(2560 * total)?);
        self.output = Some(context.allocate(2560 * total)?);
        self.short = Some(context.allocate(2560 * total - 4)?);
        Ok(())
    }
    /// The owners as the weights and products of a case, and the slots for the dual-format weights.
    fn split(&mut self, format: RoutedFormat, total: usize) -> Result<(LoanIo<'_, 'a>, DualSlots<'_, 'a>)> {
        let gate = self.gate.as_ref().ok_or(Error::ContextPoisoned)?;
        let up = self.up.as_ref().ok_or(Error::ContextPoisoned)?;
        let foreign_weight = self.foreign_weight.as_ref().ok_or(Error::ContextPoisoned)?;
        let original = self.original.as_mut().ok_or(Error::ContextPoisoned)?;
        let output = self.output.as_mut().ok_or(Error::ContextPoisoned)?;
        let short = self.short.as_mut().ok_or(Error::ContextPoisoned)?;
        let io = LoanIo { gate, up, foreign_weight, original, output, short, format, total };
        Ok((io, (&mut self.dual_gate, &mut self.dual_up)))
    }
}
/// The original grouped gate and up products of the columns, read back.
fn original_pair(
    context: &Context<'_>,
    io: &mut LoanIo<'_, '_>,
    refs: &[&RoutedGateUpQ8<'_>],
) -> Result<(Vec<u8>, Vec<u8>)> {
    context.project_routed_gate_up_columns(io.gate, refs, io.original, io.format)?;
    let expected_gate = read(io.original)?;
    context.project_routed_gate_up_columns(io.up, refs, io.original, io.format)?;
    Ok((expected_gate, read(io.original)?))
}
/// The loan projects gate and up like the original path, refuses a short output and a foreign weight, and
/// keeps the device allocation unchanged.
fn check_loan(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    io: &mut LoanIo<'_, '_>,
    refs: &[&RoutedGateUpQ8<'_>],
    (expected, allocated): (&(Vec<u8>, Vec<u8>), usize),
    report: &mut Report,
) -> Result<()> {
    let mut loan = workspace.begin_columns(refs);
    loan_gate(&mut loan, finite, io, &expected.0, report)?;
    loan_foreign_and_up(&mut loan, finite, io, &expected.1, report)?;
    drop(loan);
    report.witness_errors += usize::from(context.allocated_bytes() != allocated || workspace.is_failed());
    Ok(())
}
fn loan_gate(
    loan: &mut RoutedColumnsLoan<'_, '_, '_, '_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    io: &mut LoanIo<'_, '_>,
    expected: &[u8],
    report: &mut Report,
) -> Result<()> {
    report.witness_errors += usize::from(loan.table_uploaded);
    refuse(loan.project_gate_up(io.gate, io.short, io.format), Error::InvalidProjectionShape, report)?;
    report.witness_errors += usize::from(loan.table_uploaded);
    loan.project_gate_up(io.gate, io.output, io.format)?;
    verify_stage(finite, io.output, (RoutedFiniteStage::Gate, io.total), (expected, report))?;
    check_table(loan, report)
}
fn loan_foreign_and_up(
    loan: &mut RoutedColumnsLoan<'_, '_, '_, '_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    io: &mut LoanIo<'_, '_>,
    expected: &[u8],
    report: &mut Report,
) -> Result<()> {
    let saved = read(io.output)?;
    refuse(loan.project_gate_up(io.foreign_weight, io.output, io.format), Error::ContextMismatch, report)?;
    report.witness_errors += usize::from(read(io.output)? != saved);
    loan.project_gate_up(io.up, io.output, io.format)?;
    verify_stage(finite, io.output, (RoutedFiniteStage::Up, io.total), (expected, report))?;
    check_table(loan, report)
}
/// A new same-count loan must overwrite all pointers, never hit by shape.
fn fresh_loan(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    io: &mut LoanIo<'_, '_>,
    refs: &[&RoutedGateUpQ8<'_>],
    report: &mut Report,
) -> Result<()> {
    let (expected_gate, expected_up) = original_pair(context, io, refs)?;
    let mut fresh = workspace.begin_columns(refs);
    report.witness_errors += usize::from(fresh.table_uploaded);
    fresh.project_gate_up(io.gate, io.output, io.format)?;
    verify_stage(finite, io.output, (RoutedFiniteStage::Gate, io.total), (&expected_gate, report))?;
    check_table(&fresh, report)?;
    fresh.project_gate_up(io.up, io.output, io.format)?;
    verify_stage(finite, io.output, (RoutedFiniteStage::Up, io.total), (&expected_up, report))
}
/// The dual-format weights of the formats that have them.
fn dual_format_of(format: RoutedFormat) -> Option<MmqFormat> {
    match format {
        RoutedFormat::IQ3_XXS => Some(MmqFormat::Iq3XxsGateUp),
        RoutedFormat::IQ2_S => Some(MmqFormat::Iq2SGateUp),
        _ => None,
    }
}
/// The native dual-format loans agree with the original path (the two gate/up formats that have one).
fn dual_loan<'a>(
    context: &'a Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    ((dual_gate, dual_up), io): (DualSlots<'_, 'a>, &mut LoanIo<'_, '_>),
    (refs, (gate_raw, up_raw)): (&[&RoutedGateUpQ8<'_>], (&[u8], &[u8])),
    report: &mut Report,
) -> Result<()> {
    let Some(kind) = dual_format_of(io.format) else { return Ok(()) };
    *dual_gate = Some(context.mmq_weights(kind, gate_raw)?);
    *dual_up = Some(context.mmq_weights(kind, up_raw)?);
    let gate = dual_gate.as_ref().ok_or(Error::ContextPoisoned)?;
    let up = dual_up.as_ref().ok_or(Error::ContextPoisoned)?;
    dual_stages(workspace, finite, (gate, up), (refs, io), report)
}
fn dual_stages(
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    (gate, up): (&MmqWeights<'_>, &MmqWeights<'_>),
    (refs, io): (&[&RoutedGateUpQ8<'_>], &mut LoanIo<'_, '_>),
    report: &mut Report,
) -> Result<()> {
    gate.native_gate_up_columns(refs, io.original)?;
    let expected_gate = read(io.original)?;
    up.native_gate_up_columns(refs, io.original)?;
    let expected_up = read(io.original)?;
    let mut loan = workspace.begin_columns(refs);
    gate.native_gate_up_columns_loan(&mut loan, io.output)?;
    verify_stage(finite, io.output, (RoutedFiniteStage::Gate, io.total), (&expected_gate, report))?;
    up.native_gate_up_columns_loan(&mut loan, io.output)?;
    verify_stage(finite, io.output, (RoutedFiniteStage::Up, io.total), (&expected_up, report))?;
    check_table(&loan, report)
}
/// No columns and too many columns are refused.
fn invalid_columns(
    workspace: &mut RoutedGroupWorkspace<'_>,
    io: &mut LoanIo<'_, '_>,
    first: &RoutedGateUpQ8<'_>,
    report: &mut Report,
) -> Result<()> {
    for refs in [Vec::new(), vec![first; 65]] {
        let mut invalid = workspace.begin_columns(&refs);
        refuse(invalid.project_gate_up(io.gate, io.output, io.format), Error::InvalidProjectionShape, report)?;
        report.witness_errors += usize::from(invalid.table_uploaded);
    }
    Ok(())
}
fn mixed_pair(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    report: &mut Report,
) -> Result<()> {
    let input = upload(context, &input(3))?;
    let gate = upload(context, &raw(RoutedFormat::IQ3_S, 11))?;
    let up = upload(context, &raw(RoutedFormat::IQ4_XS, 79))?;
    let mut original = context.allocate(2560)?;
    let mut output = context.allocate(2560)?;
    let weights = (&gate, &up);
    let operation = mixed_run(context, workspace, finite, (&input, weights), (&mut original, &mut output), report);
    let mut cleanup = Ok(());
    for buffer in [input, gate, up, original, output] {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
fn mixed_run(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    (input, weights): (&DeviceBuffer<'_>, (&DeviceBuffer<'_>, &DeviceBuffer<'_>)),
    products: (&mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    report: &mut Report,
) -> Result<()> {
    let owner = context.prepare_routed_gate_up_q8(input)?;
    let operation = mixed_stages(context, workspace, finite, (&[&owner], weights), products, report);
    combine(operation, owner.close())
}
/// A gate of one format and an up of another, through one loan.
fn mixed_stages(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    (refs, (gate, up)): (&[&RoutedGateUpQ8<'_>], (&DeviceBuffer<'_>, &DeviceBuffer<'_>)),
    (original, output): (&mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    report: &mut Report,
) -> Result<()> {
    context.project_routed_gate_up_columns(gate, refs, original, RoutedFormat::IQ3_S)?;
    let expected_gate = read(original)?;
    context.project_routed_gate_up_columns(up, refs, original, RoutedFormat::IQ4_XS)?;
    let expected_up = read(original)?;
    let mut loan = workspace.begin_columns(refs);
    loan.project_gate_up(gate, output, RoutedFormat::IQ3_S)?;
    verify_stage(finite, output, (RoutedFiniteStage::Gate, 1), (&expected_gate, report))?;
    loan.project_gate_up(up, output, RoutedFormat::IQ4_XS)?;
    verify_stage(finite, output, (RoutedFiniteStage::Up, 1), (&expected_up, report))
}
fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut workspace = Some(context.routed_group_workspace()?);
    let mut finite = None;
    let mut report = Report::default();
    let operation = (|| {
        finite = Some(context.routed_stage_finite_guard()?);
        let workspace = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
        let finite = finite.as_mut().ok_or(Error::ContextPoisoned)?;
        for format in [RoutedFormat::IQ3_XXS, RoutedFormat::IQ2_S, RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
            for total in [1usize, 64] {
                case(context, foreign, workspace, finite, format, total, &mut report)?;
            }
        }
        mixed_pair(context, workspace, finite, &mut report)?;
        report.witness_errors +=
            usize::from(context.allocated_bytes() != ALLOCATED_BYTES + 4 || foreign.allocated_bytes() != 0);
        Ok(report)
    })();
    let cleanup = combine(
        finite.take().map_or(Ok(()), RoutedStageFiniteGuard::close),
        workspace.take().map_or(Ok(()), RoutedGroupWorkspace::close),
    );
    drop(finite);
    drop(workspace);
    combine(operation, cleanup)
}
#[test]
#[ignore = "Root schedules only the changed borrowed-table component"]
fn original_first_columns_loan_gate_up_fresh_order_guards_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(16 * 1024 * 1024).expect("Context");
    let foreign = match device.create_context(16 * 1024 * 1024) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = context.close();
            panic!("foreign {primary:?}; cleanup={cleanup:?}");
        }
    };
    let operation = run(&context, &foreign);
    let allocated = context.allocated_bytes();
    let other = foreign.allocated_bytes();
    let poisoned = context.is_poisoned() || foreign.is_poisoned();
    let cleanup = combine(context.close(), foreign.close());
    let report = combine(operation, cleanup).expect("loan fixture plus all Context cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(other, 0);
    assert!(!poisoned);
    assert_eq!(report.products, 30);
    assert_eq!(report.words, 825600);
    assert_eq!(report.differences, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!(report.guards, report.refusals);
    eprintln!("ROUTED-COLUMNS-LOAN {report:?}; extra_device_bytes=0; cleanup=0; component_only=true");
}
