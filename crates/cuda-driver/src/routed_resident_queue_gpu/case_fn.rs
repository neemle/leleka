//! Moved out of the parent module by STRA-338: fn case.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn case(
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
