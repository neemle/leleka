//! Moved out of the parent module by STRA-338: fn upload, fn read, fn gu_weights, fn down_weights, fn input, fn numeric.

#[allow(unused_imports)]
use super::*;


pub(super) fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    buffer.copy_from(bytes)?;
    Ok(buffer)
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.bytes];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
pub(super) fn gu_weights(format: RoutedFormat, salt: usize) -> Vec<u8> {
    let width = match format {
        RoutedFormat::IQ3_S => 110,
        RoutedFormat::IQ4_XS => 136,
        _ => unreachable!(),
    };
    let mut raw = vec![0; 640 * 10 * width];
    for (row, bytes) in raw.chunks_exact_mut(10 * width).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(width).enumerate() {
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + index * 37 + salt) & 255) as u8;
            }
            bytes[..2].copy_from_slice(&0x1400u16.to_le_bytes()); // 2^-10
        }
    }
    raw
}
pub(super) fn down_weights(format: RoutedFormat) -> Vec<u8> {
    let blocks = if format == RoutedFormat::IQ4_NL {
        20
    } else {
        10
    };
    let mut bytes = Vec::with_capacity(2560 * blocks * 18);
    for row in 0..2560 {
        for block in 0..blocks {
            bytes.extend_from_slice(&0x1400u16.to_le_bytes());
            for index in 0..16 {
                bytes.push(((row * 17 + block * 23 + index * 41) & 255) as u8);
            }
        }
    }
    bytes
}
pub(super) fn input(column: usize, zero: bool) -> Vec<u8> {
    (0usize..2560)
        .flat_map(|index| {
            let value = if zero {
                f32::from_bits(if (index + column).is_multiple_of(2) {
                    0x80000000
                } else {
                    0
                })
            } else {
                ((index * 13 + column * 7) % 43) as f32 / 16.0 - 1.25 + column as f32 / 256.0
            };
            value.to_le_bytes()
        })
        .collect()
}
pub(super) fn numeric(context: &Context<'_>, checks: &mut Vec<Comparison>) -> Result<()> {
    for format in [RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
        let gate_bytes = gu_weights(format, 11);
        let up_bytes = gu_weights(format, 79);
        let gate_weights = upload(context, &gate_bytes)?;
        let up_weights = upload(context, &up_bytes)?;
        let down_raw = [
            down_weights(RoutedFormat::IQ4_NL),
            down_weights(RoutedFormat::Q2_0),
        ];
        let down_weights = [
            upload(context, &down_raw[0])?,
            upload(context, &down_raw[1])?,
        ];
        for total in [1usize, 2, 3, 4, 5, 63, 64] {
            for zero in [false, true] {
                let inputs: Vec<_> = (0..total)
                    .map(|column| upload(context, &input(column, zero)))
                    .collect::<Result<_>>()?;
                let prepared: Vec<_> = inputs
                    .iter()
                    .map(|input| context.prepare_routed_gate_up_q8(input))
                    .collect::<Result<_>>()?;
                let refs: Vec<_> = prepared.iter().collect();
                let mut scalar_gate = context.allocate(2560)?;
                let mut scalar_up = context.allocate(2560)?;
                let mut scalar_hidden = context.allocate(2560)?;
                let mut scalar_down = context.allocate(10240)?;
                let mut expected: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::new());
                // ALL original scalar operations for this complete corpus FIRST.
                for owner in &prepared {
                    context.project_routed_gate_up_prepared(
                        &gate_weights,
                        owner,
                        &mut scalar_gate,
                        format,
                    )?;
                    context.project_routed_gate_up_prepared(
                        &up_weights,
                        owner,
                        &mut scalar_up,
                        format,
                    )?;
                    expected[0].extend_from_slice(&read(&scalar_gate)?);
                    expected[1].extend_from_slice(&read(&scalar_up)?);
                    context.moe_swiglu_f32(&scalar_gate, &scalar_up, &mut scalar_hidden)?;
                    expected[2].extend_from_slice(&read(&scalar_hidden)?);
                    for (index, down_format) in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0]
                        .into_iter()
                        .enumerate()
                    {
                        context.project_q8_1(
                            &down_weights[index],
                            &scalar_hidden,
                            &mut scalar_down,
                            ProjectionSpec {
                                kind: ProjectionKind::Routed(down_format),
                                rows: 2560,
                                columns: 640,
                            },
                        )?;
                        expected[index + 3].extend_from_slice(&read(&scalar_down)?);
                    }
                }
                scalar_down.release()?;
                scalar_hidden.release()?;
                scalar_up.release()?;
                scalar_gate.release()?;
                let mut gate = upload(context, &vec![0xa5; total * 2560])?;
                let mut up = upload(context, &vec![0xa5; total * 2560])?;
                let mut hidden = upload(context, &vec![0xa5; total * 2560])?;
                let mut down = upload(context, &vec![0xa5; total * 10240])?;
                let charge = context.allocated_bytes();
                let mut actual: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::new());
                context.project_routed_gate_up_columns(&gate_weights, &refs, &mut gate, format)?;
                context.project_routed_gate_up_columns(&up_weights, &refs, &mut up, format)?;
                actual[0] = read(&gate)?;
                actual[1] = read(&up)?;
                context.moe_swiglu_columns(&gate, &up, &mut hidden, total)?;
                actual[2] = read(&hidden)?;
                for (index, down_format) in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0]
                    .into_iter()
                    .enumerate()
                {
                    context.project_routed_down_columns(
                        &down_weights[index],
                        &hidden,
                        &mut down,
                        total,
                        down_format,
                    )?;
                    actual[index + 3] = read(&down)?;
                }
                // Repeat with fully overwritten sentinel outputs and same owners.
                gate.copy_from(&vec![0x5a; total * 2560])?;
                context.project_routed_gate_up_columns(&gate_weights, &refs, &mut gate, format)?;
                checks.push(Comparison {
                    name: format!("repeat {format:?} T{total} zero={zero}"),
                    expected: actual[0].clone(),
                    actual: read(&gate)?,
                });
                checks.push(Comparison {
                    name: "transient charge".into(),
                    expected: charge.to_le_bytes().to_vec(),
                    actual: context.allocated_bytes().to_le_bytes().to_vec(),
                });
                // Device input/weight owners are immutable across all launches.
                for (column, source) in inputs.iter().enumerate() {
                    checks.push(Comparison {
                        name: "input unchanged".into(),
                        expected: input(column, zero),
                        actual: read(source)?,
                    });
                }
                down.release()?;
                hidden.release()?;
                up.release()?;
                gate.release()?;
                drop(refs);
                for owner in prepared {
                    owner.close()?;
                }
                for source in inputs {
                    source.release()?;
                }
                for (index, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
                    checks.push(Comparison {
                        name: format!("product{index} {format:?} T{total} zero={zero}"),
                        expected,
                        actual,
                    });
                }
            }
        }
        checks.push(Comparison {
            name: "Gate weights unchanged".into(),
            expected: gate_bytes,
            actual: read(&gate_weights)?,
        });
        checks.push(Comparison {
            name: "Up weights unchanged".into(),
            expected: up_bytes,
            actual: read(&up_weights)?,
        });
        for (matrix, raw) in down_weights.into_iter().zip(down_raw) {
            checks.push(Comparison {
                name: "Down weights unchanged".into(),
                expected: raw,
                actual: read(&matrix)?,
            });
            matrix.release()?;
        }
        up_weights.release()?;
        gate_weights.release()?;
    }
    Ok(())
}
