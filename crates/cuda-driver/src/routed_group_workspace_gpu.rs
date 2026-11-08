//! Transport-storage component proof only: actual original calls complete FIRST.
//! No model binding, row transaction, cache publication or speed certificate.
use super::*;
use crate::Device;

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
        let down_shape = RoutedDownShape { columns: 1, format: RoutedFormat::IQ4_NL };
        refused(workspace.project_down_columns(&matrix, &hidden, &mut output, down_shape), report)?;
        let local = upload(context, &values(640, 1, false))?;
        let shape = (|| {
            let mut short = context.allocate(10236)?;
            let result = refused(workspace.project_down_columns(&matrix, &local, &mut short, down_shape), report);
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
                gu_case(context, owner, ProofCase { format, total, changed: total != 64 }, &mut report)?;
            }
            for format in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
                down_case(context, owner, ProofCase { format, total, changed: total != 64 }, &mut report)?;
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
/// A context one byte short of the workspace refuses it and stays empty.
fn tiny_refusal(device: &Device<'_>, report: &mut Report) -> Result<()> {
    let tiny = device.create_context(ALLOCATED_BYTES - 1)?;
    let attempt = tiny.routed_group_workspace();
    report.guards += 1;
    report.refusals += usize::from(matches!(&attempt, Err(Error::BudgetExceeded)));
    report.witness_errors += usize::from(tiny.allocated_bytes() != 0);
    drop(attempt);
    tiny.close()
}
fn run_and_tiny(device: &Device<'_>, context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut report = run(context, foreign)?;
    tiny_refusal(device, &mut report)?;
    Ok(report)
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
    let operation = run_and_tiny(&device, &context, &foreign);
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

/// The weight format, the column count and whether the activations take the changed pattern in one proof case.
#[derive(Clone, Copy)]
struct ProofCase {
    format: RoutedFormat,
    total: usize,
    changed: bool,
}
/// The context that owns the buffers of a proof case and the workspace under test.
struct Subject<'a, 'c, 'w, 'x> {
    context: &'a Context<'c>,
    workspace: &'w mut RoutedGroupWorkspace<'x>,
}
#[path = "routed_group_workspace_gpu/gu_case.rs"]
mod gu_case;
use gu_case::gu_case;
#[path = "routed_group_workspace_gpu/down_case.rs"]
mod down_case;
use down_case::down_case;
