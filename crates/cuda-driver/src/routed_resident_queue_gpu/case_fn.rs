//! Moved out of the parent module by STRA-338: fn case.

#[allow(unused_imports)]
use super::*;

/// The weights, products and inputs of one case.
struct CaseRig<'a> {
    matrices: [DeviceBuffer<'a>; 3],
    buffers: [DeviceBuffer<'a>; 4],
    inputs: Vec<DeviceBuffer<'a>>,
}
/// Prepare the Q8 columns of `inputs`, run `body` over them and close every prepared column.
fn with_columns<T>(
    context: &Context<'_>,
    inputs: &[DeviceBuffer<'_>],
    body: impl FnOnce(&[RoutedGateUpQ8<'_>]) -> Result<T>,
) -> Result<T> {
    let prepared = inputs.iter().map(|x| context.prepare_routed_gate_up_q8(x)).collect::<Result<Vec<_>>>()?;
    let step = body(&prepared);
    let mut close = Ok(());
    for item in prepared {
        close = combine(close, item.close());
    }
    combine(step, close)
}
/// Bytes of one block of a routed format.
fn block_width(format: RoutedFormat) -> usize {
    match format {
        RoutedFormat::IQ3_XXS => 98,
        RoutedFormat::IQ2_S => 82,
        RoutedFormat::IQ3_S => 110,
        RoutedFormat::IQ4_XS => 136,
        RoutedFormat::IQ4_NL | RoutedFormat::Q2_0 => 18,
    }
}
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
    let mut rig = CaseRig::allocate(context, (gu, d), t)?;
    let operation = rig.run(context, foreign, queue, (gu, d, t, faults), report);
    let mut cleanup = Ok(());
    for input in rig.inputs {
        cleanup = combine(cleanup, input.release());
    }
    for buffer in rig.buffers.into_iter().chain(rig.matrices) {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
impl<'a> CaseRig<'a> {
    fn allocate(context: &'a Context<'_>, (gu, d): (RoutedFormat, RoutedFormat), t: usize) -> Result<Self> {
        let matrices = [upload(context, &weights(gu))?, upload(context, &weights(gu))?, upload(context, &weights(d))?];
        let buffers = [
            context.allocate(t * 2560)?,
            context.allocate(t * 2560)?,
            context.allocate(t * 2560)?,
            context.allocate(t * 10240)?,
        ];
        Ok(Self { matrices, buffers, inputs: Vec::new() })
    }
    fn run(
        &mut self,
        context: &'a Context<'_>,
        foreign: &Context<'_>,
        queue: &mut RoutedResidentQueue<'_>,
        (gu, d, t, faults): (RoutedFormat, RoutedFormat, usize, bool),
        report: &mut Report,
    ) -> Result<()> {
        for c in 0..t {
            self.inputs.push(upload(context, &activation(c + 1, false))?);
        }
        for changed in [false, true] {
            self.refusal_pass(context, foreign, queue, (gu, d, changed), report)?;
        }
        if faults {
            self.fault_passes(context, queue, (gu, d), report)?;
        }
        report.errors += usize::from(queue.is_failed());
        Ok(())
    }
    /// The pair over every input as prepared columns.
    fn pair_over_inputs(
        &mut self,
        context: &Context<'_>,
        queue: &mut RoutedResidentQueue<'_>,
        (gu, d): (RoutedFormat, RoutedFormat),
        report: &mut Report,
    ) -> Result<Option<RoutedResidentRefusal>> {
        let (matrices, buffers) = (&self.matrices, &mut self.buffers);
        with_columns(context, &self.inputs, |prepared| {
            let columns: Vec<_> = prepared.iter().collect();
            pair(context, queue, matrices, gu, d, &columns, buffers, report)
        })
    }
    fn refusal_pass(
        &mut self,
        context: &Context<'_>,
        foreign: &Context<'_>,
        queue: &mut RoutedResidentQueue<'_>,
        (gu, d, changed): (RoutedFormat, RoutedFormat, bool),
        report: &mut Report,
    ) -> Result<()> {
        for (c, input) in self.inputs.iter_mut().enumerate() {
            input.copy_from(&activation(c + 1, changed))?;
        }
        let (matrices, buffers) = (&self.matrices, &mut self.buffers);
        with_columns(context, &self.inputs, |prepared| {
            let mut columns: Vec<_> = prepared.iter().collect();
            if changed {
                columns.reverse();
            }
            refusal_step(context, foreign, queue, (matrices, buffers), ((gu, d), &columns), report)
        })
    }
    fn fault_passes(
        &mut self,
        context: &Context<'_>,
        queue: &mut RoutedResidentQueue<'_>,
        (gu, d): (RoutedFormat, RoutedFormat),
        report: &mut Report,
    ) -> Result<()> {
        // Genuine T5 faults target current pipeline, not an extent refusal.
        for (role, bits) in [(0usize, 0x7c00u16), (1, 0x7e01), (2, 0xfc00)] {
            let format = if role < 2 { gu } else { d };
            let valid = weights(format);
            // All actual headers except the last remain their finite baseline.
            let at = valid.len() - block_width(format);
            self.matrices[role].copy_from_range(at, &bits.to_le_bytes())?;
            let refusal = self.pair_over_inputs(context, queue, (gu, d), report)?;
            report.faults += 1;
            report.errors += usize::from(refusal.is_none());
            self.matrices[role].copy_from(&valid)?;
        }
        self.large_values(context, queue, (gu, d), report)?;
        self.recover(context, queue, (gu, d), report)
    }
    /// Finite large GU values can overflow the native HALF Q8 scale.
    /// Compare exact old refusal FIRST; assert this is truly DownQuant.
    fn large_values(
        &mut self,
        context: &Context<'_>,
        queue: &mut RoutedResidentQueue<'_>,
        (gu, d): (RoutedFormat, RoutedFormat),
        report: &mut Report,
    ) -> Result<()> {
        let mut large = weights(gu);
        if !matches!(gu, RoutedFormat::IQ3_XXS | RoutedFormat::IQ2_S | RoutedFormat::IQ3_S | RoutedFormat::IQ4_XS) {
            return Err(Error::UnsupportedProjection);
        }
        for block in large.chunks_exact_mut(block_width(gu)) {
            block[..2].copy_from_slice(&0x7bffu16.to_le_bytes());
        }
        self.matrices[0].copy_from(&large)?;
        self.matrices[1].copy_from(&large)?;
        for input in &mut self.inputs {
            input.copy_from(&vec![1000f32.to_le_bytes(); 2560].concat())?;
        }
        let refusal = self.pair_over_inputs(context, queue, (gu, d), report)?;
        report.errors += usize::from(refusal != Some(RoutedResidentRefusal::DownQuant));
        report.faults += 1;
        Ok(())
    }
    /// The original weights and activations run clean again after the faults.
    fn recover(
        &mut self,
        context: &Context<'_>,
        queue: &mut RoutedResidentQueue<'_>,
        (gu, d): (RoutedFormat, RoutedFormat),
        report: &mut Report,
    ) -> Result<()> {
        self.matrices[0].copy_from(&weights(gu))?;
        self.matrices[1].copy_from(&weights(gu))?;
        for (c, input) in self.inputs.iter_mut().enumerate() {
            input.copy_from(&activation(c + 1, false))?;
        }
        let refusal = self.pair_over_inputs(context, queue, (gu, d), report)?;
        report.errors += usize::from(refusal.is_some());
        Ok(())
    }
}
/// One pass over the columns: the pair agrees with the original, a bad column count and a foreign weight are
/// refused, and every product is left as it was.
fn refusal_step(
    context: &Context<'_>,
    foreign: &Context<'_>,
    queue: &mut RoutedResidentQueue<'_>,
    (matrices, buffers): (&[DeviceBuffer<'_>; 3], &mut [DeviceBuffer<'_>; 4]),
    (formats, columns): ((RoutedFormat, RoutedFormat), &[&RoutedGateUpQ8<'_>]),
    report: &mut Report,
) -> Result<()> {
    let (gu, d) = formats;
    let refusal = pair(context, queue, matrices, gu, d, columns, buffers, report)?;
    report.errors += usize::from(refusal.is_some());
    let saved = buffers.iter().map(read).collect::<Result<Vec<_>>>()?;
    bad_counts(queue, (matrices, buffers), formats, columns, report);
    foreign_guard(foreign, queue, (matrices, buffers), formats, columns, report)?;
    for (expected, actual) in saved.iter().zip(buffers.iter()) {
        report.errors += usize::from(*expected != read(actual)?);
    }
    Ok(())
}
/// No columns and too many columns are refused.
fn bad_counts(
    queue: &mut RoutedResidentQueue<'_>,
    (matrices, buffers): (&[DeviceBuffer<'_>; 3], &mut [DeviceBuffer<'_>; 4]),
    (gu, d): (RoutedFormat, RoutedFormat),
    columns: &[&RoutedGateUpQ8<'_>],
    report: &mut Report,
) {
    for count in [0usize, 65] {
        let bad = vec![columns[0]; count];
        let [g, u, h, o] = &mut *buffers;
        let result = queue.compose(view(matrices, gu, d), &bad, g, u, h, o);
        report.guards += 1;
        report.errors += usize::from(!matches!(&result, Err(Error::InvalidProjectionShape)));
        drop(result);
    }
}
/// A weight of another context is refused.
fn foreign_guard(
    foreign: &Context<'_>,
    queue: &mut RoutedResidentQueue<'_>,
    (matrices, buffers): (&[DeviceBuffer<'_>; 3], &mut [DeviceBuffer<'_>; 4]),
    (gu, d): (RoutedFormat, RoutedFormat),
    columns: &[&RoutedGateUpQ8<'_>],
    report: &mut Report,
) -> Result<()> {
    let foreign_weight = upload(foreign, &weights(gu))?;
    let guard: Result<()> = (|| {
        let [g, u, h, o] = &mut *buffers;
        let weights = RoutedResidentWeights {
            gate: &foreign_weight,
            up: &matrices[1],
            down: &matrices[2],
            gu_formats: [gu; 2],
            down_format: d,
        };
        let result = queue.compose(weights, columns, g, u, h, o);
        report.guards += 1;
        report.errors += usize::from(!matches!(&result, Err(Error::ContextMismatch)));
        drop(result);
        Ok(())
    })();
    combine(guard, foreign_weight.release())
}
