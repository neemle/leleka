//! Shared-tail GPU test oracle: replays the old multi-call path stage by stage for the expected products and refusal.
//! It then composes the same case on the workspace and compares every product, status and refusal word by word.

use super::{
    Context, DenseFormat, DeviceBuffer, Error, Oracle, ProjectionKind, ProjectionSpec, Report, RestoreHandle, Result,
    SIZES, SharedDownKind, SharedExpertWorkspace, SharedGuKind, SharedTailCompletion, SharedTailRefusal, f32_bytes,
    ffi, finite, original_projection, read, weights,
};

/// A stage of the old path refused: why, and at which stage.
type Stop = Option<(SharedTailRefusal, &'static str)>;
/// A refusal of the Q8 activation is a stop at `stage`; any other error is an error.
fn refused(result: Result<()>, stage: &'static str) -> Result<Stop> {
    match result {
        Ok(()) => Ok(None),
        Err(Error::InvalidQ8Activation) => Ok(Some((SharedTailRefusal::InvalidQ8Activation, stage))),
        Err(error) => Err(error),
    }
}
/// Run `next` unless a stage already stopped the old path.
fn chain(stop: Stop, next: impl FnOnce() -> Result<Stop>) -> Result<Stop> {
    if stop.is_some() { Ok(stop) } else { next() }
}
/// The old path over one case: its outputs, the routes and the products read back so far.
struct OldPath<'a, 'c, 'i> {
    context: &'a Context<'c>,
    inputs: &'a [DeviceBuffer<'i>; 6],
    outputs: Vec<DeviceBuffer<'a>>,
    route: DeviceBuffer<'a>,
    products: Vec<Vec<u8>>,
}
impl OldPath<'_, '_, '_> {
    /// The stages in the order of the old path.
    fn stage(&mut self, index: usize, gu: SharedGuKind, down: SharedDownKind) -> Result<Stop> {
        match index {
            0 => self.gate(gu),
            1 => self.up(gu),
            2 => self.hidden(),
            3 => self.down(down),
            4 => self.scalar(),
            5 => self.scaled(),
            6 => self.route_guard(),
            _ => self.combined(),
        }
    }
    /// Read output `index` back; a nonfinite product stops the path at `stage`, a finite one is kept.
    fn product(&mut self, index: usize, stage: &'static str) -> Result<Stop> {
        let bytes = read(&self.outputs[index])?;
        if !finite(&bytes) {
            return Ok(Some((SharedTailRefusal::NonFinite, stage)));
        }
        self.products.push(bytes);
        Ok(None)
    }
    fn gate(&mut self, gu: SharedGuKind) -> Result<Stop> {
        let outcome = original_projection(self.context, &self.inputs[1], &self.inputs[0], &mut self.outputs[0], gu);
        chain(refused(outcome, "gate-quant")?, || self.product(0, "gate"))
    }
    fn up(&mut self, gu: SharedGuKind) -> Result<Stop> {
        let outcome = original_projection(self.context, &self.inputs[2], &self.inputs[0], &mut self.outputs[1], gu);
        chain(refused(outcome, "up-quant")?, || self.product(1, "up"))
    }
    fn hidden(&mut self) -> Result<Stop> {
        let (prefix, suffix) = self.outputs.split_at_mut(2);
        self.context.moe_swiglu_f32(&prefix[0], &prefix[1], &mut suffix[0])?;
        self.product(2, "hidden")
    }
    fn down(&mut self, down: SharedDownKind) -> Result<Stop> {
        let (prefix, suffix) = self.outputs.split_at_mut(3);
        let format = match down {
            SharedDownKind::Q8_0 => DenseFormat::Q8_0,
            SharedDownKind::Iq4Nl => DenseFormat::IQ4_NL,
        };
        let spec = ProjectionSpec { kind: ProjectionKind::Dense(format), rows: 2560, columns: 640 };
        let outcome = self.context.project_q8_1(&self.inputs[3], &prefix[2], &mut suffix[0], spec);
        chain(refused(outcome, "down-quant")?, || self.product(3, "down"))
    }
    fn scalar(&mut self) -> Result<Stop> {
        self.context.moe_shared_scalar_f32_bf16(&self.inputs[0], &self.inputs[4], &mut self.outputs[4])?;
        chain(self.product(4, "scalar")?, || {
            let scalar = f32::from_le_bytes(self.products[4].as_chunks::<4>().0[0]);
            Ok((!(0.0..=1.0).contains(&scalar)).then_some((SharedTailRefusal::InvalidScalar, "scalar")))
        })
    }
    fn scaled(&mut self) -> Result<Stop> {
        let (prefix, suffix) = self.outputs.split_at_mut(5);
        self.context.moe_shared_scale_f32(&prefix[3], &prefix[4], &mut suffix[0])?;
        self.product(5, "scaled")
    }
    /// The routed parts and the route weights must be finite.
    fn route_guard(&mut self) -> Result<Stop> {
        for (buffer, stage) in [(&self.inputs[5], "routed-parts"), (&self.route, "route-weights")] {
            if !finite(&read(buffer)?) {
                return Ok(Some((SharedTailRefusal::NonFinite, stage)));
            }
        }
        Ok(None)
    }
    fn combined(&mut self) -> Result<Stop> {
        let (prefix, suffix) = self.outputs.split_at_mut(6);
        self.context.moe_combine_f64(&self.inputs[5], &self.route, &prefix[5], &mut suffix[0])?;
        self.product(6, "combined")
    }
}
pub(super) fn original(
    context: &Context<'_>,
    inputs: &[DeviceBuffer<'_>; 6],
    gu: SharedGuKind,
    down: SharedDownKind,
    routes: &[f32; 10],
) -> Result<Oracle> {
    let mut outputs = Vec::new();
    for bytes in &SIZES[..7] {
        outputs.push(context.allocate(*bytes)?);
    }
    let mut route = context.allocate(40)?;
    route.copy_from(&f32_bytes(routes.iter().copied()))?;
    let mut path = OldPath { context, inputs, outputs, route, products: Vec::new() };
    let mut refusal = None;
    for index in 0..8 {
        refusal = path.stage(index, gu, down)?;
        if refusal.is_some() {
            break;
        }
    }
    Ok(Oracle { products: path.products, refusal })
}
/// The Gate/Up and down projection kinds one shared-tail case runs with.
#[derive(Clone, Copy)]
pub(super) struct ProjectionKinds {
    pub(super) gu: SharedGuKind,
    pub(super) down: SharedDownKind,
}
/// A compose request (its route weights) and the old-path result the workspace must reproduce.
#[derive(Clone, Copy)]
pub(super) struct ComposeCase<'a> {
    pub(super) routes: &'a [f32; 10],
    pub(super) oracle: &'a Oracle,
}
/// Composes the case on the workspace and compares every product, status and refusal with the old path.
pub(super) fn compare(
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &[DeviceBuffer<'_>; 6],
    kinds: ProjectionKinds,
    case: ComposeCase<'_>,
    report: &mut Report,
) -> Result<()> {
    let ProjectionKinds { gu, down } = kinds;
    let ComposeCase { routes, oracle } = case;
    let previous = workspace.generation;
    let completion = workspace.compose(&inputs[0], weights(inputs, gu, down), &inputs[5], routes)?;
    let refusal = completion.numerical_refusal().zip(completion.refusal_stage());
    report.witness_errors += usize::from(refusal != oracle.refusal);
    report.witness_errors += usize::from(completion.generation != previous + 1);
    if oracle.refusal.is_none() {
        report.witness_errors += usize::from(completion.statuses != [0; 12]);
        report.witness_errors +=
            usize::from(!completion.scalar.is_finite() || !(0.0..=1.0).contains(&completion.scalar));
        compare_products(&completion, oracle, report)?;
        let final_values =
            completion.into_final_values().map_err(|_| Error::InvalidDriverValue("unexpected shared-tail refusal"))?;
        report.witness_errors += usize::from(f32_bytes(final_values.iter().copied()) != oracle.products[6]);
    } else {
        report.witness_errors += usize::from(completion.into_final_values().is_ok());
    }
    report.witness_errors += usize::from(workspace.is_failed() || workspace.context.is_poisoned());
    Ok(())
}
/// Every product of the workspace against the old one, word by word.
fn compare_products(completion: &SharedTailCompletion<'_, '_>, oracle: &Oracle, report: &mut Report) -> Result<()> {
    for (index, expected) in oracle.products.iter().enumerate() {
        let actual = read(completion.workspace.buffer(index)?)?;
        report.words += expected.len() / 4;
        report.differences +=
            expected.as_chunks::<4>().0.iter().zip(actual.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
    }
    Ok(())
}
impl<'a, 'c> RestoreHandle<'a, 'c> {
    pub(super) fn new(buffer: &'a mut DeviceBuffer<'c>, alias: ffi::BufferHandle) -> Self {
        let saved = buffer.handle.replace(alias);
        Self { buffer, saved }
    }
}
impl Drop for RestoreHandle<'_, '_> {
    fn drop(&mut self) {
        self.buffer.handle = self.saved;
    }
}
