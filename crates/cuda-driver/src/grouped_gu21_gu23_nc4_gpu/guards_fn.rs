//! Moved out of the parent module by STRA-338: fn guards.

#[allow(unused_imports)]
use super::*;


pub(super) fn guards(context: &Context<'_>, device: &Device<'_>, checks: &mut Vec<bool>) -> Result<()> {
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
            // Genuine T5 exercises the four-column tile plus its live tail.
            // Every original scalar column completes FIRST for each fault/reset.
            let extra_inputs: Vec<_> = (2..6)
                .map(|column| upload(context, &input(column, false)))
                .collect::<Result<_>>()?;
            let extra_prepared: Vec<_> = extra_inputs
                .iter()
                .map(|input| context.prepare_routed_gate_up_q8(input))
                .collect::<Result<_>>()?;
            let mut refs = vec![&owner];
            refs.extend(extra_prepared.iter());
            let mut multi_output = upload(context, &[0xa5; 5 * 2560])?;
            // Raw numerical outputs are inspected by the same full finite
            // consumer; no usable finite product is manufactured after failure.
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
                let mut expected = Vec::new();
                for column in &refs {
                    context.project_routed_gate_up_prepared(
                        &weights,
                        column,
                        &mut scalar,
                        format,
                    )?;
                    expected.extend_from_slice(&read(&scalar)?);
                }
                context.project_routed_gate_up_columns(
                    &weights,
                    &refs,
                    &mut multi_output,
                    format,
                )?;
                let actual = read(&multi_output)?;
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
                checks.push(actual.chunks_exact(2560).all(|column| {
                    !f32::from_le_bytes(column[2556..].try_into().unwrap()).is_finite()
                }));
            }
            weights.copy_from(&raw)?;
            let mut expected = Vec::new();
            for column in &refs {
                context.project_routed_gate_up_prepared(&weights, column, &mut scalar, format)?;
                expected.extend_from_slice(&read(&scalar)?);
            }
            multi_output.copy_from(&[0x5a; 5 * 2560])?;
            context.project_routed_gate_up_columns(&weights, &refs, &mut multi_output, format)?;
            checks.push(expected == read(&multi_output)?);
            multi_output.release()?;
            drop(refs);
            for column in extra_prepared {
                column.close()?;
            }
            for input in extra_inputs {
                input.release()?;
            }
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
        // T5 table budget (40B) refuses with only39B free before output write.
        // Five genuine distinct Context/Q8 input owners, not repeated pointers.
        let small = device.create_context(raw.len() + 5 * (10240 + 2880) + 5 * 2560 + 39)?;
        let w = upload(&small, &raw)?;
        let inputs: Vec<_> = (0..5)
            .map(|column| upload(&small, &input(column, false)))
            .collect::<Result<_>>()?;
        let mut out = upload(&small, &[0xa5; 5 * 2560])?;
        let owners: Vec<_> = inputs
            .iter()
            .map(|input| small.prepare_routed_gate_up_q8(input))
            .collect::<Result<_>>()?;
        let refs: Vec<_> = owners.iter().collect();
        let charge = small.allocated_bytes();
        checks.push(
            small.project_routed_gate_up_columns(&w, &refs, &mut out, format)
                == Err(Error::BudgetExceeded),
        );
        checks.push(read(&out)? == vec![0xa5; 5 * 2560] && small.allocated_bytes() == charge);
        drop(refs);
        for owner in owners {
            owner.close()?;
        }
        out.release()?;
        for input in inputs {
            input.release()?;
        }
        w.release()?;
        checks.push(small.allocated_bytes() == 0);
        small.close()?;
    }
    Ok(())
}
