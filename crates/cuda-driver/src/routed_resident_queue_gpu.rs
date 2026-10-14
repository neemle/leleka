//! New queue component only. Original synchronized pipeline completes FIRST.
//! Does not fabricate binding/slot/row/commit or inject transport failures.
use super::*;
use crate::Driver;
const ENABLE: &str = "LELEKA_STRA169_RUN_ROUTED_RESIDENT_QUEUE";
#[derive(Default, Debug)]
struct Report {
    products: usize,
    words: usize,
    differences: usize,
    guards: usize,
    faults: usize,
    errors: usize,
}
fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(e) => combine(Err(e), buffer.release()),
    }
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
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
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + i * 37 + 11) & 255) as u8;
            }
            // Keep ordinary composed SwiGLU sums representable by native Q8_1
            // HALF headers. Large finite/NaN refusal cases overwrite this below.
            let scale = if matches!(format, RoutedFormat::IQ4_NL | RoutedFormat::Q2_0) {
                0x1400u16
            } else {
                0x0010u16
            };
            bytes[..2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    raw
}
fn activation(column: usize, changed: bool) -> Vec<u8> {
    (0usize..2560)
        .flat_map(|i| {
            let x = if column.is_multiple_of(7) {
                f32::from_bits(if i.is_multiple_of(2) { 0x8000_0000 } else { 0 })
            } else {
                ((i * 13 + column * 7 + usize::from(changed) * 19) % 43) as f32 / 16.0 - 1.25
            };
            x.to_le_bytes()
        })
        .collect()
}
fn view<'a, 'ctx>(
    matrices: &'a [DeviceBuffer<'ctx>; 3],
    gu: RoutedFormat,
    d: RoutedFormat,
) -> RoutedResidentWeights<'a, 'ctx> {
    RoutedResidentWeights {
        gate: &matrices[0],
        up: &matrices[1],
        down: &matrices[2],
        gu_formats: [gu; 2],
        down_format: d,
    }
}
fn finite(bytes: &[u8]) -> bool {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|v| f32::from_le_bytes(*v).is_finite())
}
fn original(
    context: &Context<'_>,
    weights: RoutedResidentWeights<'_, '_>,
    columns: &[&RoutedGateUpQ8<'_>],
    buffers: &mut [DeviceBuffer<'_>; 4],
) -> Result<(Option<RoutedResidentRefusal>, Vec<Vec<u8>>)> {
    let [gate, up, hidden, down] = &mut *buffers;
    let mut products = Vec::new();
    context.project_routed_gate_up_columns(weights.gate, columns, gate, weights.gu_formats[0])?;
    products.push(read(gate)?);
    if !finite(&products[0]) {
        return Ok((Some(RoutedResidentRefusal::Gate), products));
    }
    context.project_routed_gate_up_columns(weights.up, columns, up, weights.gu_formats[1])?;
    products.push(read(up)?);
    if !finite(&products[1]) {
        return Ok((Some(RoutedResidentRefusal::Up), products));
    }
    context.moe_swiglu_columns(gate, up, hidden, columns.len())?;
    products.push(read(hidden)?);
    if !finite(&products[2]) {
        return Ok((Some(RoutedResidentRefusal::Hidden), products));
    }
    match context.project_routed_down_columns(
        weights.down,
        hidden,
        down,
        columns.len(),
        weights.down_format,
    ) {
        Ok(()) => {}
        Err(Error::InvalidQ8Activation) => {
            return Ok((Some(RoutedResidentRefusal::DownQuant), products));
        }
        Err(e) => return Err(e),
    }
    products.push(read(down)?);
    Ok((
        (!finite(&products[3])).then_some(RoutedResidentRefusal::Down),
        products,
    ))
}
fn compare(original: &[u8], actual: &[u8], report: &mut Report) {
    report.products += 1;
    report.errors += usize::from(original.len() != actual.len());
    for (a, b) in original
        .as_chunks::<4>()
        .0
        .iter()
        .zip(actual.as_chunks::<4>().0)
    {
        report.words += 1;
        report.differences += usize::from(a != b);
    }
}
#[allow(clippy::too_many_arguments)]
fn pair(
    context: &Context<'_>,
    queue: &mut RoutedResidentQueue<'_>,
    matrices: &[DeviceBuffer<'_>; 3],
    gu: RoutedFormat,
    d: RoutedFormat,
    columns: &[&RoutedGateUpQ8<'_>],
    buffers: &mut [DeviceBuffer<'_>; 4],
    report: &mut Report,
) -> Result<Option<RoutedResidentRefusal>> {
    // Baseline FIRST; no expected tensors generated by the queue.
    let (expected, products) = original(context, view(matrices, gu, d), columns, buffers)?;
    let [gate, up, hidden, down] = &mut *buffers;
    let completion = queue.compose(view(matrices, gu, d), columns, gate, up, hidden, down)?;
    let actual = completion.numerical_refusal();
    if expected.is_some() || actual != expected {
        eprintln!("routed queue gu={gu:?} down={d:?} T={} original={expected:?} queued={actual:?}", columns.len());
    }
    report.errors += usize::from(actual != expected);
    report.errors += usize::from(completion.completed_down().is_some() != expected.is_none());
    report.errors += usize::from(
        completion.completed_hidden().is_some()
            != matches!(
                expected,
                None | Some(RoutedResidentRefusal::DownQuant | RoutedResidentRefusal::Down)
            ),
    );
    // Original finite-prefix products are meaningful even on refusal; later
    // speculative products are neither expected nor published.
    drop(completion);
    for (product, actual) in products.iter().zip(buffers.iter()) {
        compare(product, &read(actual)?, report);
    }
    Ok(actual)
}
#[allow(clippy::too_many_arguments)]
fn case(
    context: &Context<'_>,
    foreign: &Context<'_>,
    queue: &mut RoutedResidentQueue<'_>,
    gu: RoutedFormat,
    d: RoutedFormat,
    t: usize,
    faults: bool,
    report: &mut Report,
) -> Result<()> {
    let mut matrices = [
        upload(context, &weights(gu))?,
        upload(context, &weights(gu))?,
        upload(context, &weights(d))?,
    ];
    let mut buffers = [
        context.allocate(t * 2560)?,
        context.allocate(t * 2560)?,
        context.allocate(t * 2560)?,
        context.allocate(t * 10240)?,
    ];
    let mut inputs = Vec::new();
    let operation = (|| {
        for c in 0..t {
            inputs.push(upload(context, &activation(c + 1, false))?);
        }
        for changed in [false, true] {
            for (c, input) in inputs.iter_mut().enumerate() {
                input.copy_from(&activation(c + 1, changed))?;
            }
            let prepared = inputs
                .iter()
                .map(|x| context.prepare_routed_gate_up_q8(x))
                .collect::<Result<Vec<_>>>()?;
            let step = (|| {
                let mut columns: Vec<_> = prepared.iter().collect();
                if changed {
                    columns.reverse();
                }
                let refusal = pair(
                    context,
                    queue,
                    &matrices,
                    gu,
                    d,
                    &columns,
                    &mut buffers,
                    report,
                )?;
                report.errors += usize::from(refusal.is_some());
                let saved = buffers.iter().map(read).collect::<Result<Vec<_>>>()?;
                for count in [0usize, 65] {
                    let bad = vec![columns[0]; count];
                    let [g, u, h, o] = &mut buffers;
                    let result = queue.compose(view(&matrices, gu, d), &bad, g, u, h, o);
                    report.guards += 1;
                    report.errors +=
                        usize::from(!matches!(&result, Err(Error::InvalidProjectionShape)));
                    drop(result);
                }
                let foreign_weight = upload(foreign, &weights(gu))?;
                let guard: Result<()> = (|| {
                    let [g, u, h, o] = &mut buffers;
                    let result = queue.compose(
                        RoutedResidentWeights {
                            gate: &foreign_weight,
                            up: &matrices[1],
                            down: &matrices[2],
                            gu_formats: [gu; 2],
                            down_format: d,
                        },
                        &columns,
                        g,
                        u,
                        h,
                        o,
                    );
                    report.guards += 1;
                    report.errors += usize::from(!matches!(&result, Err(Error::ContextMismatch)));
                    drop(result);
                    Ok(())
                })();
                combine(guard, foreign_weight.release())?;
                for (expected, actual) in saved.iter().zip(&buffers) {
                    report.errors += usize::from(*expected != read(actual)?);
                }
                Ok(())
            })();
            let mut close = Ok(());
            for item in prepared {
                close = combine(close, item.close());
            }
            combine(step, close)?;
        }
        if faults {
            // Genuine T5 faults target current pipeline, not an extent refusal.
            for (role, bits) in [(0usize, 0x7c00u16), (1, 0x7e01), (2, 0xfc00)] {
                let format = if role < 2 { gu } else { d };
                let valid = weights(format);
                let (_, _, width) = match format {
                    RoutedFormat::IQ3_XXS => (640, 10, 98),
                    RoutedFormat::IQ2_S => (640, 10, 82),
                    RoutedFormat::IQ3_S => (640, 10, 110),
                    RoutedFormat::IQ4_XS => (640, 10, 136),
                    RoutedFormat::IQ4_NL => (2560, 20, 18),
                    RoutedFormat::Q2_0 => (2560, 10, 18),
                };
                // All actual headers except the last remain their finite baseline.
                let at = valid.len() - width;
                matrices[role].copy_from_range(at, &bits.to_le_bytes())?;
                let prepared = inputs
                    .iter()
                    .map(|x| context.prepare_routed_gate_up_q8(x))
                    .collect::<Result<Vec<_>>>()?;
                let columns: Vec<_> = prepared.iter().collect();
                let step = pair(
                    context,
                    queue,
                    &matrices,
                    gu,
                    d,
                    &columns,
                    &mut buffers,
                    report,
                );
                let mut close = Ok(());
                for item in prepared {
                    close = combine(close, item.close());
                }
                let refusal = combine(step, close)?;
                report.faults += 1;
                report.errors += usize::from(refusal.is_none());
                matrices[role].copy_from(&valid)?;
            }
            // Finite large GU values can overflow the native HALF Q8 scale.
            // Compare exact old refusal FIRST; assert this is truly DownQuant.
            let mut large = weights(gu);
            let width = match gu {
                RoutedFormat::IQ3_XXS => 98,
                RoutedFormat::IQ2_S => 82,
                RoutedFormat::IQ3_S => 110,
                RoutedFormat::IQ4_XS => 136,
                _ => return Err(Error::UnsupportedProjection),
            };
            for block in large.chunks_exact_mut(width) {
                block[..2].copy_from_slice(&0x7bffu16.to_le_bytes());
            }
            matrices[0].copy_from(&large)?;
            matrices[1].copy_from(&large)?;
            for input in &mut inputs {
                input.copy_from(&vec![1000f32.to_le_bytes(); 2560].concat())?;
            }
            let prepared = inputs
                .iter()
                .map(|x| context.prepare_routed_gate_up_q8(x))
                .collect::<Result<Vec<_>>>()?;
            let columns: Vec<_> = prepared.iter().collect();
            let step = pair(
                context,
                queue,
                &matrices,
                gu,
                d,
                &columns,
                &mut buffers,
                report,
            );
            let mut close = Ok(());
            for item in prepared {
                close = combine(close, item.close());
            }
            report.errors +=
                usize::from(combine(step, close)? != Some(RoutedResidentRefusal::DownQuant));
            report.faults += 1;
            matrices[0].copy_from(&weights(gu))?;
            matrices[1].copy_from(&weights(gu))?;
            for (c, input) in inputs.iter_mut().enumerate() {
                input.copy_from(&activation(c + 1, false))?;
            }
            let prepared = inputs
                .iter()
                .map(|x| context.prepare_routed_gate_up_q8(x))
                .collect::<Result<Vec<_>>>()?;
            let columns: Vec<_> = prepared.iter().collect();
            let step = pair(
                context,
                queue,
                &matrices,
                gu,
                d,
                &columns,
                &mut buffers,
                report,
            );
            let mut close = Ok(());
            for item in prepared {
                close = combine(close, item.close());
            }
            report.errors += usize::from(combine(step, close)?.is_some());
        }
        report.errors += usize::from(queue.is_failed());
        Ok(())
    })();
    let mut cleanup = Ok(());
    for input in inputs {
        cleanup = combine(cleanup, input.release());
    }
    for buffer in buffers.into_iter().chain(matrices) {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut queue = Some(context.routed_resident_queue()?);
    let mut report = Report::default();
    let operation = (|| {
        let owner = queue.as_mut().ok_or(Error::ContextPoisoned)?;
        report.errors += usize::from(owner.allocated_bytes() != CHARGE);
        for t in [1usize, 64] {
            for gu in [
                RoutedFormat::IQ3_XXS,
                RoutedFormat::IQ2_S,
                RoutedFormat::IQ3_S,
                RoutedFormat::IQ4_XS,
            ] {
                for d in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
                    case(context, foreign, owner, gu, d, t, false, &mut report)?;
                }
            }
        }
        case(
            context,
            foreign,
            owner,
            RoutedFormat::IQ3_XXS,
            RoutedFormat::IQ4_NL,
            5,
            true,
            &mut report,
        )?;
        report.errors +=
            usize::from(context.allocated_bytes() != CHARGE || foreign.allocated_bytes() != 0);
        Ok(report)
    })();
    let close = queue.take().map_or(Ok(()), RoutedResidentQueue::close);
    drop(queue);
    combine(operation, close)
}
#[test]
#[ignore = "Root sole new resident queue original-first component gate"]
fn original_first_routed_resident_pipeline_all_products_refusals_reset_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device
        .create_context(16 * 1024 * 1024)
        .expect("bounded Context");
    let foreign = match device.create_context(16 * 1024 * 1024) {
        Ok(v) => v,
        Err(e) => {
            let _ = context.close();
            panic!("foreign Context {e:?}");
        }
    };
    let result = run(&context, &foreign);
    let left = [context.allocated_bytes(), foreign.allocated_bytes()];
    let closes = [context.close(), foreign.close()];
    // Every actual Context has been closed before numerical assertions.
    for close in closes {
        close.expect("closed Context");
    }
    assert_eq!(left, [0, 0]);
    let report = result.expect("queue numerical corpus");
    assert_eq!(report.errors, 0, "{report:?}");
    assert_eq!(report.differences, 0, "{report:?}");
    assert!(report.words > 4_000_000 && report.guards > 0 && report.faults == 4);
    let tiny = device.create_context(CHARGE - 1).expect("tiny Context");
    let refusal = tiny.routed_resident_queue();
    let refused = matches!(&refusal, Err(Error::BudgetExceeded));
    drop(refusal);
    let allocated = tiny.allocated_bytes();
    let close = tiny.close();
    close.expect("tiny close");
    assert!(refused);
    assert_eq!(allocated, 0);
    eprintln!("ROUTED-RESIDENT-QUEUE {report:?}");
}
