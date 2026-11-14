//! GPU proof cases of the routed resident queue: for each gate/up and down format and column count, it runs the
//! original path first, then the queue, and pins identical products, bad-count and foreign-weight refusals.

use super::{
    Context, DeviceBuffer, Error, Report, Result, RoutedFormat, RoutedGateUpQ8, RoutedResidentOutputs,
    RoutedResidentQueue, RoutedResidentRefusal, RoutedResidentWeights, activation, combine, pair, read, upload, view,
    weights,
};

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
/// The gate/up and down formats, the column count and whether the fault passes run, for one proof case.
#[derive(Clone, Copy)]
pub(super) struct CaseSpec {
    pub(super) gate_up: RoutedFormat,
    pub(super) down: RoutedFormat,
    pub(super) columns: usize,
    pub(super) has_faults: bool,
}
/// The owning context, the queue under test and the report the checks accumulate into.
pub(super) struct QueueProof<'a, 'c, 'q, 'x, 'r> {
    pub(super) context: &'a Context<'c>,
    pub(super) queue: &'q mut RoutedResidentQueue<'x>,
    pub(super) report: &'r mut Report,
}
/// Runs one case: the original path first, then the queue, the refusals and (when asked) the fault passes.
pub(super) fn case<'a>(
    context: &'a Context<'_>,
    foreign: &Context<'_>,
    queue: &mut RoutedResidentQueue<'_>,
    spec: CaseSpec,
    report: &mut Report,
) -> Result<()> {
    let CaseSpec { gate_up: gu, down: d, columns: t, .. } = spec;
    let mut rig = CaseRig::allocate(context, (gu, d), t)?;
    let operation = rig.run(foreign, &mut QueueProof { context, queue, report }, spec);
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
    /// Uploads the columns, runs the refusal passes with the original and the changed activations and the fault passes.
    fn run(&mut self, foreign: &Context<'_>, proof: &mut QueueProof<'a, '_, '_, '_, '_>, spec: CaseSpec) -> Result<()> {
        let CaseSpec { gate_up: gu, down: d, columns: t, has_faults } = spec;
        for c in 0..t {
            self.inputs.push(upload(proof.context, &activation(c + 1, false))?);
        }
        for changed in [false, true] {
            self.refusal_pass(foreign, proof, spec, changed)?;
        }
        if has_faults {
            self.fault_passes(proof.context, proof.queue, (gu, d), proof.report)?;
        }
        proof.report.errors += usize::from(proof.queue.is_failed());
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
            pair(&mut QueueProof { context, queue, report }, view(matrices, gu, d), &columns, buffers)
        })
    }
    /// One refusal pass over the columns, in original or (when `changed`) reversed order with the changed activations.
    fn refusal_pass(
        &mut self,
        foreign: &Context<'_>,
        proof: &mut QueueProof<'a, '_, '_, '_, '_>,
        spec: CaseSpec,
        changed: bool,
    ) -> Result<()> {
        for (c, input) in self.inputs.iter_mut().enumerate() {
            input.copy_from(&activation(c + 1, changed))?;
        }
        let (matrices, buffers) = (&self.matrices, &mut self.buffers);
        with_columns(proof.context, &self.inputs, |prepared| {
            let mut columns: Vec<_> = prepared.iter().collect();
            if changed {
                columns.reverse();
            }
            refusal_step(foreign, proof, (matrices, buffers), ((spec.gate_up, spec.down), &columns))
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
    foreign: &Context<'_>,
    proof: &mut QueueProof<'_, '_, '_, '_, '_>,
    (matrices, buffers): (&[DeviceBuffer<'_>; 3], &mut [DeviceBuffer<'_>; 4]),
    (formats, columns): ((RoutedFormat, RoutedFormat), &[&RoutedGateUpQ8<'_>]),
) -> Result<()> {
    let (gu, d) = formats;
    let refusal = pair(proof, view(matrices, gu, d), columns, buffers)?;
    proof.report.errors += usize::from(refusal.is_some());
    let saved = buffers.iter().map(read).collect::<Result<Vec<_>>>()?;
    bad_counts(proof.queue, (matrices, buffers), formats, columns, proof.report);
    foreign_guard(foreign, proof, (matrices, buffers), formats, columns)?;
    for (expected, actual) in saved.iter().zip(buffers.iter()) {
        proof.report.errors += usize::from(*expected != read(actual)?);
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
        let result =
            queue.compose(view(matrices, gu, d), &bad, RoutedResidentOutputs { gate: g, up: u, hidden: h, down: o });
        report.guards += 1;
        report.errors += usize::from(!matches!(&result, Err(Error::InvalidProjectionShape)));
        drop(result);
    }
}
/// A weight of another context is refused.
fn foreign_guard(
    foreign: &Context<'_>,
    proof: &mut QueueProof<'_, '_, '_, '_, '_>,
    (matrices, buffers): (&[DeviceBuffer<'_>; 3], &mut [DeviceBuffer<'_>; 4]),
    (gu, d): (RoutedFormat, RoutedFormat),
    columns: &[&RoutedGateUpQ8<'_>],
) -> Result<()> {
    let QueueProof { queue, report, .. } = proof;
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
        let result = queue.compose(weights, columns, RoutedResidentOutputs { gate: g, up: u, hidden: h, down: o });
        report.guards += 1;
        report.errors += usize::from(!matches!(&result, Err(Error::ContextMismatch)));
        drop(result);
        Ok(())
    })();
    combine(guard, foreign_weight.release())
}
