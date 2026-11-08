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
                let mut proof = LoanProof { workspace: &mut *workspace, finite: &mut *finite, report: &mut report };
                case(context, foreign, &mut proof, format, total)?;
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

/// The workspace under test, its finite-stage guard and the report the checks of a case accumulate into.
struct LoanProof<'a, 'x, 'y> {
    workspace: &'a mut RoutedGroupWorkspace<'x>,
    finite: &'a mut RoutedStageFiniteGuard<'y>,
    report: &'a mut Report,
}
#[path = "routed_columns_loan_gpu/loan_cases.rs"]
mod loan_cases;
use loan_cases::{case, mixed_pair};
