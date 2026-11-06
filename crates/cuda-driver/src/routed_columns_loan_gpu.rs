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
fn case(
    context: &Context<'_>,
    foreign: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    finite: &mut RoutedStageFiniteGuard<'_>,
    format: RoutedFormat,
    total: usize,
    report: &mut Report,
) -> Result<()> {
    let mut gate = None;
    let mut up = None;
    let mut foreign_weight = None;
    let mut original = None;
    let mut output = None;
    let mut short = None;
    let mut dual_gate = None;
    let mut dual_up = None;
    let mut inputs = Vec::new();
    let operation = (|| {
        let gate_raw = raw(format, 11);
        let up_raw = raw(format, 79);
        gate = Some(upload(context, &gate_raw)?);
        up = Some(upload(context, &up_raw)?);
        foreign_weight = Some(upload(foreign, &gate_raw)?);
        for i in 0..total {
            inputs.push(upload(context, &input(i))?);
        }
        let prepared =
            inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input)).collect::<Result<Vec<_>>>()?;
        let operation = (|| {
            let mut refs: Vec<_> = prepared.iter().collect();
            original = Some(context.allocate(2560 * total)?);
            output = Some(context.allocate(2560 * total)?);
            short = Some(context.allocate(2560 * total - 4)?);
            let gate = gate.as_ref().ok_or(Error::ContextPoisoned)?;
            let up = up.as_ref().ok_or(Error::ContextPoisoned)?;
            let original = original.as_mut().ok_or(Error::ContextPoisoned)?;
            let output = output.as_mut().ok_or(Error::ContextPoisoned)?;
            let short = short.as_mut().ok_or(Error::ContextPoisoned)?;
            // Original Gate/Up completion and complete finite bytes precede loan.
            context.project_routed_gate_up_columns(gate, &refs, original, format)?;
            let expected_gate = read(original)?;
            context.project_routed_gate_up_columns(up, &refs, original, format)?;
            let expected_up = read(original)?;
            let allocated = context.allocated_bytes();
            let mut loan = workspace.begin_columns(&refs);
            report.witness_errors += usize::from(loan.table_uploaded);
            refuse(loan.project_gate_up(gate, short, format), Error::InvalidProjectionShape, report)?;
            report.witness_errors += usize::from(loan.table_uploaded);
            loan.project_gate_up(gate, output, format)?;
            report.witness_errors += usize::from(!finite.check_stage(output, RoutedFiniteStage::Gate, total)?);
            compare(&expected_gate, &read(output)?, report);
            check_table(&loan, report)?;
            let saved = read(output)?;
            refuse(
                loan.project_gate_up(foreign_weight.as_ref().ok_or(Error::ContextPoisoned)?, output, format),
                Error::ContextMismatch,
                report,
            )?;
            report.witness_errors += usize::from(read(output)? != saved);
            loan.project_gate_up(up, output, format)?;
            report.witness_errors += usize::from(!finite.check_stage(output, RoutedFiniteStage::Up, total)?);
            compare(&expected_up, &read(output)?, report);
            check_table(&loan, report)?;
            drop(loan);
            report.witness_errors += usize::from(context.allocated_bytes() != allocated || workspace.is_failed());
            if total == 64 {
                refs.reverse();
                context.project_routed_gate_up_columns(gate, &refs, original, format)?;
                let expected_gate = read(original)?;
                context.project_routed_gate_up_columns(up, &refs, original, format)?;
                let expected_up = read(original)?;
                // A new same-count loan must overwrite all pointers, never hit by shape.
                let mut fresh = workspace.begin_columns(&refs);
                report.witness_errors += usize::from(fresh.table_uploaded);
                fresh.project_gate_up(gate, output, format)?;
                report.witness_errors += usize::from(!finite.check_stage(output, RoutedFiniteStage::Gate, total)?);
                compare(&expected_gate, &read(output)?, report);
                check_table(&fresh, report)?;
                fresh.project_gate_up(up, output, format)?;
                report.witness_errors += usize::from(!finite.check_stage(output, RoutedFiniteStage::Up, total)?);
                compare(&expected_up, &read(output)?, report);
                drop(fresh);
                let kind = match format {
                    RoutedFormat::IQ3_XXS => Some(MmqFormat::Iq3XxsGateUp),
                    RoutedFormat::IQ2_S => Some(MmqFormat::Iq2SGateUp),
                    _ => None,
                };
                if let Some(kind) = kind {
                    dual_gate = Some(context.mmq_weights(kind, &gate_raw)?);
                    dual_up = Some(context.mmq_weights(kind, &up_raw)?);
                    let gate = dual_gate.as_ref().ok_or(Error::ContextPoisoned)?;
                    let up = dual_up.as_ref().ok_or(Error::ContextPoisoned)?;
                    gate.native_gate_up_columns(&refs, original)?;
                    let expected_gate = read(original)?;
                    up.native_gate_up_columns(&refs, original)?;
                    let expected_up = read(original)?;
                    let mut loan = workspace.begin_columns(&refs);
                    gate.native_gate_up_columns_loan(&mut loan, output)?;
                    report.witness_errors +=
                        usize::from(!finite.check_stage(output, RoutedFiniteStage::Gate, total)?);
                    compare(&expected_gate, &read(output)?, report);
                    up.native_gate_up_columns_loan(&mut loan, output)?;
                    report.witness_errors += usize::from(!finite.check_stage(output, RoutedFiniteStage::Up, total)?);
                    compare(&expected_up, &read(output)?, report);
                    check_table(&loan, report)?;
                }
            }
            for refs in [Vec::new(), vec![&prepared[0]; 65]] {
                let mut invalid = workspace.begin_columns(&refs);
                refuse(invalid.project_gate_up(gate, output, format), Error::InvalidProjectionShape, report)?;
                report.witness_errors += usize::from(invalid.table_uploaded);
            }
            Ok(())
        })();
        let mut cleanup = Ok(());
        for owner in prepared {
            cleanup = combine(cleanup, owner.close());
        }
        combine(operation, cleanup)
    })();
    let mut cleanup = Ok(());
    for buffer in
        gate.into_iter().chain(up).chain(foreign_weight).chain(original).chain(output).chain(short).chain(inputs)
    {
        cleanup = combine(cleanup, buffer.release());
    }
    for owner in dual_gate.into_iter().chain(dual_up) {
        cleanup = combine(cleanup, owner.close());
    }
    combine(operation, cleanup)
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
    let operation = (|| {
        let owner = context.prepare_routed_gate_up_q8(&input)?;
        let operation = (|| {
            let refs = [&owner];
            context.project_routed_gate_up_columns(&gate, &refs, &mut original, RoutedFormat::IQ3_S)?;
            let expected_gate = read(&original)?;
            context.project_routed_gate_up_columns(&up, &refs, &mut original, RoutedFormat::IQ4_XS)?;
            let expected_up = read(&original)?;
            let mut loan = workspace.begin_columns(&refs);
            loan.project_gate_up(&gate, &mut output, RoutedFormat::IQ3_S)?;
            report.witness_errors += usize::from(!finite.check_stage(&output, RoutedFiniteStage::Gate, 1)?);
            compare(&expected_gate, &read(&output)?, report);
            loan.project_gate_up(&up, &mut output, RoutedFormat::IQ4_XS)?;
            report.witness_errors += usize::from(!finite.check_stage(&output, RoutedFiniteStage::Up, 1)?);
            compare(&expected_up, &read(&output)?, report);
            Ok(())
        })();
        combine(operation, owner.close())
    })();
    let mut cleanup = Ok(());
    for buffer in [input, gate, up, original, output] {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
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
