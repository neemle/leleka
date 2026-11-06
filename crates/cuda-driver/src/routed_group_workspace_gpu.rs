//! Transport-storage component proof only: actual original calls complete FIRST.
//! No model binding, row transaction, cache publication or speed certificate.
use super::*;

const ENABLE: &str = "LELEKA_STRA172_RUN_ROUTED_GROUP_WORKSPACE";
#[derive(Default, Debug)]
struct Report {
    products: usize,
    words: usize,
    disagreements: usize,
    guards: usize,
    refusals: usize,
    resets: usize,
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
fn weights(format: RoutedFormat) -> Vec<u8> {
    let (rows, blocks, width) = match format {
        RoutedFormat::IQ3_XXS => (640, 10, 98),
        RoutedFormat::IQ2_S => (640, 10, 82),
        RoutedFormat::IQ3_S => (640, 10, 110),
        RoutedFormat::IQ4_XS => (640, 10, 136),
        RoutedFormat::IQ4_NL => (2560, 20, 18),
        RoutedFormat::Q2_0 => (2560, 10, 18),
    };
    let mut raw = vec![0; rows * blocks * width];
    for (row, bytes) in raw.chunks_exact_mut(blocks * width).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(width).enumerate() {
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + index * 37 + 11) & 255) as u8;
            }
            bytes[..2].copy_from_slice(&0x1400u16.to_le_bytes());
        }
    }
    raw
}
fn dual_format(format: RoutedFormat) -> Option<MmqFormat> {
    match format {
        RoutedFormat::IQ3_XXS => Some(MmqFormat::Iq3XxsGateUp),
        RoutedFormat::IQ2_S => Some(MmqFormat::Iq2SGateUp),
        RoutedFormat::IQ4_NL => Some(MmqFormat::Iq4NlDown),
        RoutedFormat::Q2_0 => Some(MmqFormat::Q2Down),
        _ => None,
    }
}
fn values(words: usize, column: usize, changed: bool) -> Vec<u8> {
    (0usize..words)
        .flat_map(|i| {
            let value = if (column + usize::from(changed)).is_multiple_of(11) {
                f32::from_bits(if i.is_multiple_of(2) { 0x8000_0000 } else { 0 })
            } else {
                ((i * 13 + column * 7 + usize::from(changed) * 19) % 43) as f32 / 16.0 - 1.25
            };
            value.to_le_bytes()
        })
        .collect()
}
fn compare(original: &[u8], actual: &[u8], report: &mut Report) {
    report.products += 1;
    report.witness_errors += usize::from(original.len() != actual.len());
    for (a, b) in original.as_chunks::<4>().0.iter().zip(actual.as_chunks::<4>().0) {
        report.words += 1;
        report.disagreements += usize::from(a != b);
        report.witness_errors += usize::from(!f32::from_le_bytes(*a).is_finite());
    }
}
fn refused(result: Result<()>, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(Error::InvalidProjectionShape | Error::ContextMismatch | Error::UnsupportedProjection) => {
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
fn gu_case(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    format: RoutedFormat,
    total: usize,
    changed: bool,
    report: &mut Report,
) -> Result<()> {
    let mut matrix = None;
    let mut dual = None;
    let mut inputs = Vec::new();
    let mut reference = None;
    let mut output = None;
    let operation = (|| {
        let raw = weights(format);
        matrix = Some(upload(context, &raw)?);
        if let Some(kind) = dual_format(format) {
            dual = Some(context.mmq_weights(kind, &raw)?);
        }
        for column in 0..total {
            inputs.push(upload(context, &values(2560, column, changed))?);
        }
        let prepared =
            inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input)).collect::<Result<Vec<_>>>()?;
        let products = (|| {
            let mut refs: Vec<_> = prepared.iter().collect();
            if changed {
                refs.reverse();
            }
            reference = Some(context.allocate(total * 2560)?);
            output = Some(context.allocate(total * 2560)?);
            let matrix = matrix.as_ref().ok_or(Error::ContextPoisoned)?;
            let reference = reference.as_mut().ok_or(Error::ContextPoisoned)?;
            let output = output.as_mut().ok_or(Error::ContextPoisoned)?;
            // Unchanged original raw path completes and full output is read FIRST.
            context.project_routed_gate_up_columns(matrix, &refs, reference, format)?;
            let original = read(reference)?;
            let allocated = context.allocated_bytes();
            workspace.table.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0xa5; TABLE_BYTES])?;
            workspace.project_gate_up_columns(matrix, &refs, output, format)?;
            compare(&original, &read(output)?, report);
            let table = read(workspace.table.as_ref().ok_or(Error::ContextPoisoned)?)?;
            report.witness_errors += usize::from(table[total * 8..].iter().any(|b| *b != 0xa5));
            for (pointer, owner) in table[..total * 8].as_chunks::<8>().0.iter().zip(&refs) {
                let scratch = owner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
                report.witness_errors += usize::from(
                    u64::from_le_bytes(*pointer) != scratch.handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
                );
            }
            if let Some(dual) = dual.as_ref() {
                dual.native_gate_up_columns(&refs, reference)?;
                let original = read(reference)?;
                dual.native_gate_up_columns_in(workspace, &refs, output)?;
                compare(&original, &read(output)?, report);
            }
            // The active pointer prefix must be completely overwritten on repeat.
            refs.reverse();
            context.project_routed_gate_up_columns(matrix, &refs, reference, format)?;
            let original = read(reference)?;
            workspace.project_gate_up_columns(matrix, &refs, output, format)?;
            compare(&original, &read(output)?, report);
            report.resets += 1;
            report.witness_errors += usize::from(context.allocated_bytes() != allocated || workspace.is_failed());
            let saved = read(output)?;
            refused(workspace.project_gate_up_columns(matrix, &[], output, format), report)?;
            let excess = vec![refs[0]; 65];
            refused(workspace.project_gate_up_columns(matrix, &excess, output, format), report)?;
            refused(workspace.project_gate_up_columns(matrix, &refs, output, RoutedFormat::Q2_0), report)?;
            report.witness_errors += usize::from(read(output)? != saved || workspace.is_failed());
            Ok(())
        })();
        let mut cleanup = Ok(());
        for owner in prepared {
            cleanup = combine(cleanup, owner.close());
        }
        combine(products, cleanup)
    })();
    let mut cleanup = Ok(());
    for input in inputs {
        cleanup = combine(cleanup, input.release());
    }
    for buffer in reference.into_iter().chain(output).chain(matrix) {
        cleanup = combine(cleanup, buffer.release());
    }
    if let Some(owner) = dual {
        cleanup = combine(cleanup, owner.close());
    }
    combine(operation, cleanup)
}
fn down_case(
    context: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    format: RoutedFormat,
    total: usize,
    changed: bool,
    report: &mut Report,
) -> Result<()> {
    let mut matrix = None;
    let mut dual = None;
    let mut hidden = None;
    let mut reference = None;
    let mut output = None;
    let operation = (|| {
        let raw = weights(format);
        matrix = Some(upload(context, &raw)?);
        dual = Some(context.mmq_weights(dual_format(format).ok_or(Error::UnsupportedProjection)?, &raw)?);
        let mut valid = Vec::new();
        for column in 0..total {
            valid.extend_from_slice(&values(640, column, changed));
        }
        hidden = Some(upload(context, &valid)?);
        reference = Some(context.allocate(total * 10240)?);
        output = Some(context.allocate(total * 10240)?);
        let matrix = matrix.as_ref().ok_or(Error::ContextPoisoned)?;
        let hidden = hidden.as_mut().ok_or(Error::ContextPoisoned)?;
        let reference = reference.as_mut().ok_or(Error::ContextPoisoned)?;
        let output = output.as_mut().ok_or(Error::ContextPoisoned)?;
        context.project_routed_down_columns(matrix, hidden, reference, total, format)?;
        let original = read(reference)?;
        let allocated = context.allocated_bytes();
        workspace.q8.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0xa5; Q8_BYTES])?;
        workspace.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&u32::MAX.to_le_bytes())?;
        workspace.project_down_columns(matrix, hidden, output, total, format)?;
        compare(&original, &read(output)?, report);
        let q8 = read(workspace.q8.as_ref().ok_or(Error::ContextPoisoned)?)?;
        report.witness_errors += usize::from(q8[total * 720..].iter().any(|b| *b != 0xa5));
        report.witness_errors += usize::from(read(workspace.status.as_ref().ok_or(Error::ContextPoisoned)?)? != [0; 4]);
        let dual = dual.as_ref().ok_or(Error::ContextPoisoned)?;
        dual.native_down_columns(hidden, total as u32, reference)?;
        let original = read(reference)?;
        dual.native_down_columns_in(workspace, hidden, total as u32, output)?;
        compare(&original, &read(output)?, report);
        // Genuine active T5/max geometry for numerical faults, not extent refusal.
        for bits in [0x7fc0_0001u32, 0x7f80_0000, 0xff80_0000] {
            hidden.copy_from_range(valid.len() - 4, &bits.to_le_bytes())?;
            let before = read(output)?;
            let old = context.project_routed_down_columns(matrix, hidden, reference, total, format);
            let new = workspace.project_down_columns(matrix, hidden, output, total, format);
            report.guards += 1;
            report.refusals += usize::from(
                matches!(&old, Err(Error::InvalidQ8Activation)) && matches!(&new, Err(Error::InvalidQ8Activation)),
            );
            if !matches!(&old, Err(Error::InvalidQ8Activation)) {
                old?;
            }
            if !matches!(&new, Err(Error::InvalidQ8Activation)) {
                new?;
            }
            report.witness_errors += usize::from(read(output)? != before || workspace.is_failed());
            hidden.copy_from(&valid)?;
            context.project_routed_down_columns(matrix, hidden, reference, total, format)?;
            let original = read(reference)?;
            workspace.project_down_columns(matrix, hidden, output, total, format)?;
            compare(&original, &read(output)?, report);
            report.resets += 1;
        }
        for count in [0, 65, usize::MAX] {
            refused(workspace.project_down_columns(matrix, hidden, output, count, format), report)?;
        }
        refused(workspace.project_down_columns(matrix, hidden, output, total, RoutedFormat::IQ3_S), report)?;
        report.witness_errors += usize::from(context.allocated_bytes() != allocated || workspace.is_failed());
        Ok(())
    })();
    let mut cleanup = Ok(());
    for buffer in reference.into_iter().chain(output).chain(hidden).chain(matrix) {
        cleanup = combine(cleanup, buffer.release());
    }
    if let Some(owner) = dual {
        cleanup = combine(cleanup, owner.close());
    }
    combine(operation, cleanup)
}
fn foreign_and_shape(
    context: &Context<'_>,
    foreign: &Context<'_>,
    workspace: &mut RoutedGroupWorkspace<'_>,
    report: &mut Report,
) -> Result<()> {
    let matrix = upload(context, &weights(RoutedFormat::IQ4_NL))?;
    let hidden = upload(foreign, &values(640, 1, false))?;
    let mut output = context.allocate(10240)?;
    let operation = (|| {
        refused(workspace.project_down_columns(&matrix, &hidden, &mut output, 1, RoutedFormat::IQ4_NL), report)?;
        let local = upload(context, &values(640, 1, false))?;
        let shape = (|| {
            let mut short = context.allocate(10236)?;
            let result =
                refused(workspace.project_down_columns(&matrix, &local, &mut short, 1, RoutedFormat::IQ4_NL), report);
            combine(result, short.release())
        })();
        combine(shape, local.release())?;
        report.witness_errors += usize::from(workspace.is_failed());
        Ok(())
    })();
    combine(operation, combine(combine(matrix.release(), hidden.release()), output.release()))
}
fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut workspace = Some(context.routed_group_workspace()?);
    let mut report = Report::default();
    let operation = (|| {
        let owner = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
        report.witness_errors += usize::from(owner.allocated_bytes() != ALLOCATED_BYTES);
        for total in [64usize, 5, 1, 5] {
            for format in [RoutedFormat::IQ3_XXS, RoutedFormat::IQ2_S, RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
                gu_case(context, owner, format, total, total != 64, &mut report)?;
            }
            for format in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
                down_case(context, owner, format, total, total != 64, &mut report)?;
            }
        }
        foreign_and_shape(context, foreign, owner, &mut report)?;
        report.witness_errors +=
            usize::from(context.allocated_bytes() != ALLOCATED_BYTES || foreign.allocated_bytes() != 0);
        Ok(report)
    })();
    let cleanup = workspace.take().map_or(Ok(()), RoutedGroupWorkspace::close);
    drop(workspace);
    combine(operation, cleanup)
}
#[test]
#[ignore = "Root schedules one new fixed grouped transport comparison"]
fn original_first_group_workspace_all_products_active_spans_reset_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(16 * 1024 * 1024).expect("bounded Context");
    let foreign = match device.create_context(16 * 1024 * 1024) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = context.close();
            panic!("foreign: {primary:?}; cleanup={cleanup:?}");
        }
    };
    let operation = (|| {
        let mut report = run(&context, &foreign)?;
        let tiny = device.create_context(ALLOCATED_BYTES - 1)?;
        let attempt = tiny.routed_group_workspace();
        report.guards += 1;
        report.refusals += usize::from(matches!(&attempt, Err(Error::BudgetExceeded)));
        report.witness_errors += usize::from(tiny.allocated_bytes() != 0);
        drop(attempt);
        tiny.close()?;
        Ok(report)
    })();
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    let poisoned = context.is_poisoned() || foreign.is_poisoned();
    let cleanup = combine(context.close(), foreign.close());
    let report = combine(operation, cleanup).expect("fixture plus exhaustive Context cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(foreign_allocated, 0);
    assert!(!poisoned);
    assert!(report.words > 0);
    assert_eq!(report.disagreements, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!(report.guards, report.refusals);
    eprintln!("ROUTED-GROUP-WORKSPACE {report:?}; bytes={ALLOCATED_BYTES}; cleanup=0; component_only=true");
}
