//! One owned-staging component proof. Original borrowed transport runs FIRST.
//! No source/binding certificate, model gate, transport-fault injection or speed proof.
use super::*;
const ENABLE: &str = "LELEKA_STRA172_RUN_OWNED_GATE_UP_UPLOAD";
#[derive(Default, Debug)]
struct Report {
    bytes: usize,
    words: usize,
    differences: usize,
    guards: usize,
    refusals: usize,
    witness_errors: usize,
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
fn raw(kind: MmqFormat) -> Vec<u8> {
    let width = if kind == MmqFormat::Iq3XxsGateUp { 98 } else { 82 };
    let mut bytes = vec![0; 640 * 10 * width];
    for (row, matrix_row) in bytes.chunks_exact_mut(10 * width).enumerate() {
        for (block, bytes) in matrix_row.chunks_exact_mut(width).enumerate() {
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + index * 37 + 11) & 255) as u8;
            }
            bytes[..2].copy_from_slice(&0x1400u16.to_le_bytes());
        }
    }
    bytes
}
fn shape(kind: MmqFormat) -> ProjectionSpec {
    ProjectionSpec {
        kind: ProjectionKind::Routed(if kind == MmqFormat::Iq3XxsGateUp {
            RoutedFormat::IQ3_XXS
        } else {
            RoutedFormat::IQ2_S
        }),
        rows: 640,
        columns: 2560,
    }
}
fn consumed(bytes: &[u8], report: &mut Report) -> Vec<u8> {
    let original = bytes.to_vec().into_boxed_slice();
    let pointer = original.as_ptr();
    let owned = original.into_vec();
    report.witness_errors += usize::from(owned.as_ptr() != pointer);
    owned
}
fn compare_bytes(original: &[u8], actual: &[u8], report: &mut Report) {
    report.witness_errors += usize::from(original.len() != actual.len());
    report.bytes += original.len();
    report.differences += original.iter().zip(actual).filter(|(a, b)| a != b).count();
}
fn refused<T>(result: Result<T>, expected: Error, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(error) if error == expected => {
            report.refusals += 1;
            Ok(())
        }
        Ok(_) => {
            report.witness_errors += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}
fn copy_bytes(context: &Context<'_>, report: &mut Report) -> Result<()> {
    let mut original = context.allocate(256)?;
    let mut candidate = match context.allocate(256) {
        Ok(buffer) => buffer,
        Err(primary) => return combine(Err(primary), original.release()),
    };
    let operation = (|| {
        let bytes: Vec<_> = (0u8..=255).collect();
        original.copy_from(&bytes)?;
        let expected = read(&original)?;
        candidate.copy_from_owned(consumed(&bytes, report))?;
        compare_bytes(&expected, &read(&candidate)?, report);
        for actual in [255usize, 257] {
            let expected = Error::ShapeMismatch { expected: 256, actual };
            refused(original.copy_from(&vec![0; actual]), expected.clone(), report)?;
            refused(candidate.copy_from_owned(vec![0; actual]), expected, report)?;
            compare_bytes(&bytes, &read(&candidate)?, report);
        }
        let changed: Vec<_> = bytes.into_iter().rev().collect();
        original.copy_from(&changed)?;
        let expected = read(&original)?;
        candidate.copy_from_owned(consumed(&changed, report))?;
        compare_bytes(&expected, &read(&candidate)?, report);
        Ok(())
    })();
    combine(operation, combine(original.release(), candidate.release()))
}
fn products(context: &Context<'_>, foreign: &Context<'_>, kind: MmqFormat, report: &mut Report) -> Result<()> {
    let bytes = raw(kind);
    // The unchanged old borrowed constructor and whole readback complete FIRST.
    let original = context.mmq_weights(kind, &bytes)?;
    let mut candidate = None;
    let mut other_original = None;
    let mut other = None;
    let mut activation = None;
    let mut expected = None;
    let mut actual = None;
    let operation = (|| {
        let original_bytes = read(original.native_buffer()?)?;
        candidate = Some(context.mmq_weights_owned_gate_up(shape(kind), kind, consumed(&bytes, report))?);
        let candidate = candidate.as_ref().ok_or(Error::ContextPoisoned)?;
        compare_bytes(&original_bytes, &read(candidate.native_buffer()?)?, report);
        let layout = kind.layout(1)?;
        report.witness_errors += usize::from(layout.raw_weight != layout.weight || original_bytes != bytes);
        activation = Some(context.allocate(10240)?);
        expected = Some(context.allocate(2560)?);
        actual = Some(context.allocate(2560)?);
        let activation = activation.as_mut().ok_or(Error::ContextPoisoned)?;
        let expected = expected.as_mut().ok_or(Error::ContextPoisoned)?;
        let actual = actual.as_mut().ok_or(Error::ContextPoisoned)?;
        for pattern in [0usize, 1, 2] {
            let input: Vec<_> = (0usize..2560)
                .flat_map(|index| {
                    let value = if pattern == 2 {
                        f32::from_bits(if index.is_multiple_of(2) { 0x8000_0000 } else { 0 })
                    } else {
                        ((index * 13 + pattern * 19) % 43) as f32 / 16.0 - 1.25
                    };
                    value.to_le_bytes()
                })
                .collect();
            activation.copy_from(&input)?;
            let prepared = context.prepare_routed_gate_up_q8(activation)?;
            let projected = (|| {
                original.native_gate_up_prepared(&prepared, expected)?;
                let reference = read(expected)?;
                candidate.native_gate_up_prepared(&prepared, actual)?;
                let observed = read(actual)?;
                compare_bytes(&reference, &observed, report);
                for word in reference.as_chunks::<4>().0 {
                    report.words += 1;
                    report.witness_errors += usize::from(!f32::from_le_bytes(*word).is_finite());
                }
                if pattern == 0 {
                    other_original = Some(foreign.mmq_weights(kind, &bytes)?);
                    refused(
                        other_original
                            .as_ref()
                            .ok_or(Error::ContextPoisoned)?
                            .native_gate_up_prepared(&prepared, actual),
                        Error::ContextMismatch,
                        report,
                    )?;
                    other = Some(foreign.mmq_weights_owned_gate_up(shape(kind), kind, consumed(&bytes, report))?);
                    refused(
                        other.as_ref().ok_or(Error::ContextPoisoned)?.native_gate_up_prepared(&prepared, actual),
                        Error::ContextMismatch,
                        report,
                    )?;
                    compare_bytes(&reference, &read(actual)?, report);
                }
                Ok(())
            })();
            combine(projected, prepared.close())?;
        }
        Ok(())
    })();
    let mut cleanup = original.close();
    if let Some(owner) = candidate {
        cleanup = combine(cleanup, owner.close());
    }
    if let Some(owner) = other_original {
        cleanup = combine(cleanup, owner.close());
    }
    if let Some(owner) = other {
        cleanup = combine(cleanup, owner.close());
    }
    for buffer in expected.into_iter().chain(actual).chain(activation) {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
fn admission(context: &Context<'_>, kind: MmqFormat, report: &mut Report) -> Result<()> {
    let bytes = raw(kind);
    let allocated = context.allocated_bytes();
    for actual in [bytes.len() - 1, bytes.len() + 1] {
        refused(context.mmq_weights(kind, &vec![0; actual]), Error::InvalidProjectionShape, report)?;
        refused(
            context.mmq_weights_owned_gate_up(shape(kind), kind, vec![0; actual]),
            Error::InvalidProjectionShape,
            report,
        )?;
    }
    for bad in [
        ProjectionSpec { rows: 639, ..shape(kind) },
        ProjectionSpec { columns: 2559, ..shape(kind) },
        ProjectionSpec { kind: ProjectionKind::Dense(DenseFormat::Q4_K), ..shape(kind) },
        shape(if kind == MmqFormat::Iq3XxsGateUp { MmqFormat::Iq2SGateUp } else { MmqFormat::Iq3XxsGateUp }),
    ] {
        refused(context.mmq_weights_owned_gate_up(bad, kind, bytes.clone()), Error::InvalidProjectionShape, report)?;
    }
    for down in [MmqFormat::Iq4NlDown, MmqFormat::Q2Down] {
        refused(
            context.mmq_weights_owned_gate_up(shape(kind), down, bytes.clone()),
            Error::UnsupportedProjection,
            report,
        )?;
    }
    let width = kind.layout(1)?.block_bytes;
    for index in [0, bytes.len() - width] {
        for bits in [0x7e01u16, 0x7c00, 0xfc00] {
            let mut invalid = bytes.clone();
            invalid[index..index + 2].copy_from_slice(&bits.to_le_bytes());
            refused(context.mmq_weights(kind, &invalid), Error::InvalidQ8Activation, report)?;
            refused(context.mmq_weights_owned_gate_up(shape(kind), kind, invalid), Error::InvalidQ8Activation, report)?;
        }
    }
    report.witness_errors += usize::from(context.allocated_bytes() != allocated || context.is_poisoned());
    // Completed prewrite refusals cannot poison a later genuine valid upload.
    let owner = context.mmq_weights_owned_gate_up(shape(kind), kind, consumed(&bytes, report))?;
    let verified = (|| {
        compare_bytes(&bytes, &read(owner.native_buffer()?)?, report);
        Ok(())
    })();
    combine(verified, owner.close())
}
fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut report = Report::default();
    copy_bytes(context, &mut report)?;
    for kind in [MmqFormat::Iq3XxsGateUp, MmqFormat::Iq2SGateUp] {
        products(context, foreign, kind, &mut report)?;
        admission(context, kind, &mut report)?;
    }
    Ok(report)
}
#[test]
#[ignore = "Root schedules one changed owned staging comparison"]
fn original_first_owned_gate_up_bytes_products_refusals_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(8 * 1024 * 1024).expect("Context");
    let foreign = match device.create_context(8 * 1024 * 1024) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = context.close();
            panic!("foreign {primary:?}; cleanup={cleanup:?}");
        }
    };
    let operation = (|| {
        let mut report = run(&context, &foreign)?;
        for kind in [MmqFormat::Iq3XxsGateUp, MmqFormat::Iq2SGateUp] {
            let bytes = raw(kind);
            let tiny = device.create_context(bytes.len() - 1)?;
            let old = tiny.mmq_weights(kind, &bytes);
            let new = tiny.mmq_weights_owned_gate_up(shape(kind), kind, consumed(&bytes, &mut report));
            report.guards += 1;
            report.refusals +=
                usize::from(matches!(&old, Err(Error::BudgetExceeded)) && matches!(&new, Err(Error::BudgetExceeded)));
            drop(old);
            drop(new);
            report.witness_errors += usize::from(tiny.allocated_bytes() != 0 || tiny.is_poisoned());
            tiny.close()?;
        }
        Ok(report)
    })();
    let allocated = context.allocated_bytes();
    let other_allocated = foreign.allocated_bytes();
    let poisoned = context.is_poisoned() || foreign.is_poisoned();
    let cleanup = combine(context.close(), foreign.close());
    let report = combine(operation, cleanup).expect("fixture with all owners/Context cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(other_allocated, 0);
    assert!(!poisoned);
    assert_eq!(report.words, 3840);
    assert_eq!(report.differences, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!(report.guards, report.refusals);
    eprintln!("OWNED-GATE-UP {report:?}; cleanup=0; component_only=true; transport_fault_injection=false");
}
