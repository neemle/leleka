//! Refusal checks of the NC4 grouped gate/up GPU proof: shape, short and foreign owners, malformed outputs, the
//! four-column tile plus live tail after fault and reset, and the 40-byte table budget refusal.

use super::{
    Context, Device, DeviceBuffer, Error, Result, RoutedFormat, RoutedGateUpQ8, gu_weights, input, read, upload,
};

/// One gate/up format: real owners the refusal checks run against.
struct GuardRig<'a> {
    format: RoutedFormat,
    raw: Vec<u8>,
    valid: Vec<u8>,
    weights: DeviceBuffer<'a>,
    output: DeviceBuffer<'a>,
    scalar: DeviceBuffer<'a>,
}

fn is_finite_words(bytes: &[u8]) -> impl Iterator<Item = bool> + '_ {
    bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x).is_finite())
}

impl<'a> GuardRig<'a> {
    fn new(context: &'a Context<'_>, format: RoutedFormat) -> Result<(Self, DeviceBuffer<'a>)> {
        let raw = gu_weights(format, 11);
        let weights = upload(context, &raw)?;
        let valid = input(1, false);
        let activation = upload(context, &valid)?;
        let output = upload(context, &[0xa5; 2560])?;
        let scalar = context.allocate(2560)?;
        Ok((Self { format, raw, valid, weights, output, scalar }, activation))
    }

    fn shape_refusals(&mut self, context: &Context<'_>, owner: &RoutedGateUpQ8<'_>, checks: &mut Vec<bool>) {
        let format = self.format;
        let (weights, output) = (&self.weights, &mut self.output);
        checks.push(
            context.project_routed_gate_up_columns(weights, &[], output, format) == Err(Error::InvalidProjectionShape),
        );
        let too_many = vec![owner; 65];
        checks.push(
            context.project_routed_gate_up_columns(weights, &too_many, output, format)
                == Err(Error::InvalidProjectionShape),
        );
        checks.push(
            context.project_routed_gate_up_columns(weights, &[owner], output, RoutedFormat::IQ4_NL)
                == Err(Error::UnsupportedProjection),
        );
    }

    fn short_refusals(
        &mut self,
        context: &Context<'_>,
        owner: &RoutedGateUpQ8<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        let mut short = context.allocate(2556)?;
        checks.push(
            context.project_routed_gate_up_columns(&self.weights, &[owner], &mut short, self.format)
                == Err(Error::InvalidProjectionShape),
        );
        short.release()?;
        let short_weight = context.allocate(self.raw.len() - 2)?;
        checks.push(
            context.project_routed_gate_up_columns(&short_weight, &[owner], &mut self.output, self.format)
                == Err(Error::InvalidProjectionShape),
        );
        short_weight.release()
    }

    fn foreign_refusal(
        &mut self,
        context: &Context<'_>,
        device: &Device<'_>,
        owner: &RoutedGateUpQ8<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        let foreign = device.create_context(self.raw.len() + 4096)?;
        let foreign_weight = upload(&foreign, &self.raw)?;
        checks.push(
            context.project_routed_gate_up_columns(&foreign_weight, &[owner], &mut self.output, self.format)
                == Err(Error::ContextMismatch),
        );
        foreign_weight.release()?;
        checks.push(foreign.allocated_bytes() == 0);
        foreign.close()?;
        checks.push(read(&self.output)? == vec![0xa5; 2560]);
        Ok(())
    }

    /// Raw numerical outputs are inspected by the same full finite
    /// consumer; no usable finite product is manufactured after failure.
    fn malformed_columns(
        &mut self,
        context: &Context<'_>,
        refs: &[&RoutedGateUpQ8<'_>],
        multi_output: &mut DeviceBuffer<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        let block_bytes = if self.format == RoutedFormat::IQ3_S { 110 } else { 136 };
        for bits in [0x7e01u16, 0x7c00, 0xfc00] {
            let mut malformed = self.raw.clone();
            let last = (640 * 10 - 1) * block_bytes;
            malformed[last..last + 2].copy_from_slice(&bits.to_le_bytes());
            self.weights.copy_from(&malformed)?;
            let expected = self.scalar_columns(context, refs)?;
            context.project_routed_gate_up_columns(&self.weights, refs, multi_output, self.format)?;
            let actual = read(multi_output)?;
            checks.push(is_finite_words(&expected).eq(is_finite_words(&actual)));
            checks.push(
                actual
                    .as_chunks::<2560>()
                    .0
                    .iter()
                    .all(|column| !f32::from_le_bytes(column[2556..].try_into().unwrap()).is_finite()),
            );
        }
        Ok(())
    }

    fn scalar_columns(&mut self, context: &Context<'_>, refs: &[&RoutedGateUpQ8<'_>]) -> Result<Vec<u8>> {
        let mut expected = Vec::new();
        for column in refs {
            context.project_routed_gate_up_prepared(&self.weights, column, &mut self.scalar, self.format)?;
            expected.extend_from_slice(&read(&self.scalar)?);
        }
        Ok(expected)
    }

    fn restored_columns(
        &mut self,
        context: &Context<'_>,
        refs: &[&RoutedGateUpQ8<'_>],
        multi_output: &mut DeviceBuffer<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        self.weights.copy_from(&self.raw)?;
        let expected = self.scalar_columns(context, refs)?;
        multi_output.copy_from(&[0x5a; 5 * 2560])?;
        context.project_routed_gate_up_columns(&self.weights, refs, multi_output, self.format)?;
        checks.push(expected == read(multi_output)?);
        Ok(())
    }

    /// Genuine T5 exercises the four-column tile plus its live tail.
    /// Every original scalar column completes FIRST for each fault/reset.
    fn tile_tail_checks(
        &mut self,
        context: &Context<'_>,
        owner: &RoutedGateUpQ8<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        let extra_inputs: Vec<_> =
            (2..6).map(|column| upload(context, &input(column, false))).collect::<Result<_>>()?;
        let extra_prepared: Vec<_> =
            extra_inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input)).collect::<Result<_>>()?;
        let mut refs = vec![owner];
        refs.extend(extra_prepared.iter());
        let mut multi_output = upload(context, &[0xa5; 5 * 2560])?;
        self.malformed_columns(context, &refs, &mut multi_output, checks)?;
        self.restored_columns(context, &refs, &mut multi_output, checks)?;
        multi_output.release()?;
        drop(refs);
        close_prepared(extra_prepared)?;
        release_inputs(extra_inputs)
    }

    fn owner_checks(
        &mut self,
        context: &Context<'_>,
        device: &Device<'_>,
        activation: &DeviceBuffer<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        let owner = context.prepare_routed_gate_up_q8(activation)?;
        let charge = context.allocated_bytes();
        self.shape_refusals(context, &owner, checks);
        self.short_refusals(context, &owner, checks)?;
        self.foreign_refusal(context, device, &owner, checks)?;
        checks.push(context.allocated_bytes() == charge);
        self.tile_tail_checks(context, &owner, checks)?;
        owner.close()
    }

    fn bad_activations(
        &self,
        context: &Context<'_>,
        activation: &mut DeviceBuffer<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        for bits in [0x7fc00001u32, 0x7f800000, 0xff800000] {
            let mut bad = self.valid.clone();
            bad[10236..].copy_from_slice(&bits.to_le_bytes());
            activation.copy_from(&bad)?;
            checks.push(matches!(context.prepare_routed_gate_up_q8(activation), Err(Error::InvalidQ8Activation)));
            activation.copy_from(&self.valid)?;
            context.prepare_routed_gate_up_q8(activation)?.close()?;
        }
        Ok(())
    }

    fn release(self, activation: DeviceBuffer<'_>) -> Result<Vec<u8>> {
        self.scalar.release()?;
        self.output.release()?;
        activation.release()?;
        self.weights.release()?;
        Ok(self.raw)
    }
}

fn close_prepared(prepared: Vec<RoutedGateUpQ8<'_>>) -> Result<()> {
    for column in prepared {
        column.close()?;
    }
    Ok(())
}

fn release_inputs(inputs: Vec<DeviceBuffer<'_>>) -> Result<()> {
    for input in inputs {
        input.release()?;
    }
    Ok(())
}

/// T5 table budget (40B) refuses with only39B free before output write.
/// Five genuine distinct Context/Q8 input owners, not repeated pointers.
fn budget_refusal(device: &Device<'_>, format: RoutedFormat, raw: &[u8], checks: &mut Vec<bool>) -> Result<()> {
    let small = device.create_context(raw.len() + 5 * (10240 + 2880) + 5 * 2560 + 39)?;
    budget_run(&small, format, raw, checks)?;
    checks.push(small.allocated_bytes() == 0);
    small.close()
}

fn budget_run(small: &Context<'_>, format: RoutedFormat, raw: &[u8], checks: &mut Vec<bool>) -> Result<()> {
    let w = upload(small, raw)?;
    let inputs: Vec<_> = (0..5).map(|column| upload(small, &input(column, false))).collect::<Result<_>>()?;
    let mut out = upload(small, &[0xa5; 5 * 2560])?;
    let owners: Vec<_> = inputs.iter().map(|input| small.prepare_routed_gate_up_q8(input)).collect::<Result<_>>()?;
    let refs: Vec<_> = owners.iter().collect();
    let charge = small.allocated_bytes();
    checks.push(small.project_routed_gate_up_columns(&w, &refs, &mut out, format) == Err(Error::BudgetExceeded));
    checks.push(read(&out)? == vec![0xa5; 5 * 2560] && small.allocated_bytes() == charge);
    drop(refs);
    close_prepared(owners)?;
    out.release()?;
    release_inputs(inputs)?;
    w.release()
}

pub(super) fn guards(context: &Context<'_>, device: &Device<'_>, checks: &mut Vec<bool>) -> Result<()> {
    for format in [RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
        let (mut rig, mut activation) = GuardRig::new(context, format)?;
        rig.owner_checks(context, device, &activation, checks)?;
        rig.bad_activations(context, &mut activation, checks)?;
        let raw = rig.release(activation)?;
        budget_refusal(device, format, &raw, checks)?;
    }
    Ok(())
}
