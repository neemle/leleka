//! Source-only component proof: every original scalar product precedes adapters.
//! Genuine CUDA owners only; this is not a ModelBinding/row publication proof.
use super::*;

fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    buffer.copy_from(bytes)?;
    Ok(buffer)
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.bytes];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
fn gu_weights(format: RoutedFormat, salt: usize) -> Vec<u8> {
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
fn down_weights(format: RoutedFormat) -> Vec<u8> {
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
fn input(column: usize, zero: bool) -> Vec<u8> {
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
struct Comparison {
    name: String,
    expected: Vec<u8>,
    actual: Vec<u8>,
}
fn numeric(context: &Context<'_>, checks: &mut Vec<Comparison>) -> Result<()> {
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
        for total in [1usize, 2, 3, 4, 63, 64] {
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

fn guards(context: &Context<'_>, device: &Device<'_>, checks: &mut Vec<bool>) -> Result<()> {
    for format in [RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
        let raw = gu_weights(format, 11);
        let mut weights = upload(context, &raw)?;
        let valid = input(1, false);
        let mut activation = upload(context, &valid)?;
        let mut output = upload(context, &[0xa5; 2560])?;
        let mut scalar = context.allocate(2560)?;
        {
            let owner = context.prepare_routed_gate_up_q8(&activation)?;
            let charge = context.allocated_bytes();
            checks.push(
                context.project_routed_gate_up_columns(&weights, &[], &mut output, format)
                    == Err(Error::InvalidProjectionShape),
            );
            let too_many = vec![&owner; 65];
            checks.push(
                context.project_routed_gate_up_columns(&weights, &too_many, &mut output, format)
                    == Err(Error::InvalidProjectionShape),
            );
            checks.push(
                context.project_routed_gate_up_columns(
                    &weights,
                    &[&owner],
                    &mut output,
                    RoutedFormat::IQ4_NL,
                ) == Err(Error::UnsupportedProjection),
            );
            let mut short = context.allocate(2556)?;
            checks.push(
                context.project_routed_gate_up_columns(&weights, &[&owner], &mut short, format)
                    == Err(Error::InvalidProjectionShape),
            );
            short.release()?;
            let short_weight = context.allocate(raw.len() - 2)?;
            checks.push(
                context.project_routed_gate_up_columns(
                    &short_weight,
                    &[&owner],
                    &mut output,
                    format,
                ) == Err(Error::InvalidProjectionShape),
            );
            short_weight.release()?;
            let foreign = device.create_context(raw.len() + 4096)?;
            let foreign_weight = upload(&foreign, &raw)?;
            checks.push(
                context.project_routed_gate_up_columns(
                    &foreign_weight,
                    &[&owner],
                    &mut output,
                    format,
                ) == Err(Error::ContextMismatch),
            );
            foreign_weight.release()?;
            checks.push(foreign.allocated_bytes() == 0);
            foreign.close()?;
            checks.push(read(&output)? == vec![0xa5; 2560]);
            checks.push(context.allocated_bytes() == charge);
            // A real whole weight allocation with a late NaN/Inf header: the
            // unchanged arithmetic returns data; the original finite consumer
            // refuses it. No typed finite product is manufactured here.
            let block_bytes = if format == RoutedFormat::IQ3_S {
                110
            } else {
                136
            };
            for bits in [0x7e01u16, 0x7c00, 0xfc00] {
                let mut malformed = raw.clone();
                let last = (640 * 10 - 1) * block_bytes;
                malformed[last..last + 2].copy_from_slice(&bits.to_le_bytes());
                weights.copy_from(&malformed)?;
                context.project_routed_gate_up_prepared(&weights, &owner, &mut scalar, format)?;
                let expected = read(&scalar)?;
                context.project_routed_gate_up_columns(&weights, &[&owner], &mut output, format)?;
                let actual = read(&output)?;
                checks.push(
                    expected
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|x| f32::from_le_bytes(*x).is_finite())
                        .eq(actual
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|x| f32::from_le_bytes(*x).is_finite())),
                );
                checks.push(!f32::from_le_bytes(actual[2556..].try_into().unwrap()).is_finite());
            }
            weights.copy_from(&raw)?;
            context.project_routed_gate_up_prepared(&weights, &owner, &mut scalar, format)?;
            context.project_routed_gate_up_columns(&weights, &[&owner], &mut output, format)?;
            checks.push(read(&scalar)? == read(&output)?);
            owner.close()?;
        }
        for bits in [0x7fc00001u32, 0x7f800000, 0xff800000] {
            let mut bad = valid.clone();
            bad[10236..].copy_from_slice(&bits.to_le_bytes());
            activation.copy_from(&bad)?;
            checks.push(matches!(
                context.prepare_routed_gate_up_q8(&activation),
                Err(Error::InvalidQ8Activation)
            ));
            activation.copy_from(&valid)?;
            context.prepare_routed_gate_up_q8(&activation)?.close()?;
        }
        scalar.release()?;
        output.release()?;
        activation.release()?;
        weights.release()?;
        // Table budget (8B) refuses before any output write. All actual owners
        // exist; this is not an invented raw device address/offset test.
        let small = device.create_context(raw.len() + 10240 + 2880 + 2560 + 7)?;
        let w = upload(&small, &raw)?;
        let input = upload(&small, &valid)?;
        let mut out = upload(&small, &[0xa5; 2560])?;
        let owner = small.prepare_routed_gate_up_q8(&input)?;
        let charge = small.allocated_bytes();
        checks.push(
            small.project_routed_gate_up_columns(&w, &[&owner], &mut out, format)
                == Err(Error::BudgetExceeded),
        );
        checks.push(read(&out)? == vec![0xa5; 2560] && small.allocated_bytes() == charge);
        owner.close()?;
        out.release()?;
        input.release()?;
        w.release()?;
        checks.push(small.allocated_bytes() == 0);
        small.close()?;
    }
    Ok(())
}

#[test]
#[ignore = "root-only new native GU21/23 column adapters, no model or speed proof"]
fn original_first_gu21_gu23_full_products_refusals_reset_and_cleanup() {
    assert!(
        std::env::var("LELEKA_STRA172_RUN_GROUPED_GU21_GU23").is_ok_and(|value| value == "yes")
    );
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(32 * 1024 * 1024).unwrap();
    let mut products = Vec::new();
    let mut refusals = Vec::new();
    let work =
        numeric(&context, &mut products).and_then(|()| guards(&context, &device, &mut refusals));
    let allocated = context.allocated_bytes();
    let closed = context.close();
    assert_eq!(work, Ok(()));
    assert_eq!(allocated, 0);
    assert_eq!(closed, Ok(()));
    for check in &refusals {
        assert!(*check, "prewrite/numeric/reset guard failed");
    }
    let mut words = 0;
    for product in products {
        assert_eq!(product.actual, product.expected, "{}", product.name);
        if product.name.starts_with("product") || product.name.starts_with("repeat") {
            for word in product.actual.as_chunks::<4>().0 {
                assert!(f32::from_le_bytes(*word).is_finite(), "{}", product.name);
                words += 1;
            }
        }
    }
    assert_eq!(words, 4_208_640);
    assert_eq!(refusals.len(), 44);
    println!(
        "STRA172_GROUPED_GU21_GU23 exact_words={words} guards={} formats=21,23 down=20,42 T=1,2,3,4,63,64 allocated=0 no_model=true",
        refusals.len()
    );
}
