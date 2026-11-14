//! Refusal checks of the grouped gate/up GPU proof: wrong shape, short or foreign buffers, malformed (NaN/Inf)
//! weights, bad activations and an exhausted table budget must fail without publishing a usable product.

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

    /// A real whole weight allocation with a late NaN/Inf header: the
    /// unchanged arithmetic returns data; the original finite consumer
    /// refuses it. No typed finite product is manufactured here.
    fn malformed_weights(
        &mut self,
        context: &Context<'_>,
        owner: &RoutedGateUpQ8<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        let block_bytes = if self.format == RoutedFormat::IQ3_S { 110 } else { 136 };
        for bits in [0x7e01u16, 0x7c00, 0xfc00] {
            let mut malformed = self.raw.clone();
            let last = (640 * 10 - 1) * block_bytes;
            malformed[last..last + 2].copy_from_slice(&bits.to_le_bytes());
            self.weights.copy_from(&malformed)?;
            context.project_routed_gate_up_prepared(&self.weights, owner, &mut self.scalar, self.format)?;
            let expected = read(&self.scalar)?;
            context.project_routed_gate_up_columns(&self.weights, &[owner], &mut self.output, self.format)?;
            let actual = read(&self.output)?;
            checks.push(is_finite_words(&expected).eq(is_finite_words(&actual)));
            checks.push(!f32::from_le_bytes(actual[2556..].try_into().unwrap()).is_finite());
        }
        Ok(())
    }

    fn restored_matches(
        &mut self,
        context: &Context<'_>,
        owner: &RoutedGateUpQ8<'_>,
        checks: &mut Vec<bool>,
    ) -> Result<()> {
        self.weights.copy_from(&self.raw)?;
        context.project_routed_gate_up_prepared(&self.weights, owner, &mut self.scalar, self.format)?;
        context.project_routed_gate_up_columns(&self.weights, &[owner], &mut self.output, self.format)?;
        checks.push(read(&self.scalar)? == read(&self.output)?);
        Ok(())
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
        self.malformed_weights(context, &owner, checks)?;
        self.restored_matches(context, &owner, checks)?;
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

    fn release(self, activation: DeviceBuffer<'_>) -> Result<(Vec<u8>, Vec<u8>)> {
        self.scalar.release()?;
        self.output.release()?;
        activation.release()?;
        self.weights.release()?;
        Ok((self.raw, self.valid))
    }
}

/// Table budget (8B) refuses before any output write. All actual owners
/// exist; this is not an invented raw device address/offset test.
fn budget_refusal(
    device: &Device<'_>,
    format: RoutedFormat,
    (raw, valid): (&[u8], &[u8]),
    checks: &mut Vec<bool>,
) -> Result<()> {
    let small = device.create_context(raw.len() + 10240 + 2880 + 2560 + 7)?;
    budget_run(&small, format, (raw, valid), checks)?;
    checks.push(small.allocated_bytes() == 0);
    small.close()
}

fn budget_run(
    small: &Context<'_>,
    format: RoutedFormat,
    (raw, valid): (&[u8], &[u8]),
    checks: &mut Vec<bool>,
) -> Result<()> {
    let w = upload(small, raw)?;
    let input = upload(small, valid)?;
    let mut out = upload(small, &[0xa5; 2560])?;
    let owner = small.prepare_routed_gate_up_q8(&input)?;
    let charge = small.allocated_bytes();
    checks.push(small.project_routed_gate_up_columns(&w, &[&owner], &mut out, format) == Err(Error::BudgetExceeded));
    checks.push(read(&out)? == vec![0xa5; 2560] && small.allocated_bytes() == charge);
    owner.close()?;
    out.release()?;
    input.release()?;
    w.release()
}

pub(super) fn guards(context: &Context<'_>, device: &Device<'_>, checks: &mut Vec<bool>) -> Result<()> {
    for format in [RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
        let (mut rig, mut activation) = GuardRig::new(context, format)?;
        rig.owner_checks(context, device, &activation, checks)?;
        rig.bad_activations(context, &mut activation, checks)?;
        let (raw, valid) = rig.release(activation)?;
        budget_refusal(device, format, (&raw, &valid), checks)?;
    }
    Ok(())
}
