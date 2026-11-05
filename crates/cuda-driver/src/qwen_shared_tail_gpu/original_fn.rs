//! Moved out of the parent module by STRA-338: fn original, fn compare, impl RestoreHandle, impl Drop_for_RestoreHandle.

#[allow(unused_imports)]
use super::*;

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
    let mut products = Vec::new();
    macro_rules! projection {
        ($operation:expr, $stage:expr) => {
            match $operation {
                Ok(()) => (),
                Err(Error::InvalidQ8Activation) => {
                    return Ok(Oracle {
                        products,
                        refusal: Some((SharedTailRefusal::InvalidQ8Activation, $stage)),
                    })
                }
                Err(error) => return Err(error),
            }
        };
    }
    macro_rules! product {
        ($index:expr, $stage:expr) => {
            let bytes = read(&outputs[$index])?;
            if !finite(&bytes) {
                return Ok(Oracle {
                    products,
                    refusal: Some((SharedTailRefusal::NonFinite, $stage)),
                });
            }
            products.push(bytes);
        };
    }
    projection!(
        original_projection(context, &inputs[1], &inputs[0], &mut outputs[0], gu),
        "gate-quant"
    );
    product!(0, "gate");
    projection!(
        original_projection(context, &inputs[2], &inputs[0], &mut outputs[1], gu),
        "up-quant"
    );
    product!(1, "up");
    {
        let (prefix, suffix) = outputs.split_at_mut(2);
        context.moe_swiglu_f32(&prefix[0], &prefix[1], &mut suffix[0])?;
    }
    product!(2, "hidden");
    {
        let (prefix, suffix) = outputs.split_at_mut(3);
        projection!(
            context.project_q8_1(
                &inputs[3],
                &prefix[2],
                &mut suffix[0],
                ProjectionSpec {
                    kind: ProjectionKind::Dense(match down {
                        SharedDownKind::Q8_0 => DenseFormat::Q8_0,
                        SharedDownKind::Iq4Nl => DenseFormat::IQ4_NL,
                    }),
                    rows: 2560,
                    columns: 640,
                }
            ),
            "down-quant"
        );
    }
    product!(3, "down");
    context.moe_shared_scalar_f32_bf16(&inputs[0], &inputs[4], &mut outputs[4])?;
    product!(4, "scalar");
    let scalar = f32::from_le_bytes(products[4].as_chunks::<4>().0[0]);
    if !(0.0..=1.0).contains(&scalar) {
        return Ok(Oracle {
            products,
            refusal: Some((SharedTailRefusal::InvalidScalar, "scalar")),
        });
    }
    {
        let (prefix, suffix) = outputs.split_at_mut(5);
        context.moe_shared_scale_f32(&prefix[3], &prefix[4], &mut suffix[0])?;
    }
    product!(5, "scaled");
    for (buffer, stage) in [(&inputs[5], "routed-parts"), (&route, "route-weights")] {
        if !finite(&read(buffer)?) {
            return Ok(Oracle {
                products,
                refusal: Some((SharedTailRefusal::NonFinite, stage)),
            });
        }
    }
    {
        let (prefix, suffix) = outputs.split_at_mut(6);
        context.moe_combine_f64(&inputs[5], &route, &prefix[5], &mut suffix[0])?;
    }
    product!(6, "combined");
    Ok(Oracle {
        products,
        refusal: None,
    })
}
pub(super) fn compare(
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &[DeviceBuffer<'_>; 6],
    gu: SharedGuKind,
    down: SharedDownKind,
    routes: &[f32; 10],
    oracle: &Oracle,
    report: &mut Report,
) -> Result<()> {
    let previous = workspace.generation;
    let completion =
        workspace.compose(&inputs[0], weights(inputs, gu, down), &inputs[5], routes)?;
    let refusal = completion
        .numerical_refusal()
        .zip(completion.refusal_stage());
    report.witness_errors += usize::from(refusal != oracle.refusal);
    report.witness_errors += usize::from(completion.generation != previous + 1);
    if oracle.refusal.is_none() {
        report.witness_errors += usize::from(completion.statuses != [0; 12]);
        report.witness_errors += usize::from(
            !completion.scalar.is_finite() || !(0.0..=1.0).contains(&completion.scalar),
        );
        for (index, expected) in oracle.products.iter().enumerate() {
            let actual = read(completion.workspace.buffer(index)?)?;
            report.words += expected.len() / 4;
            report.differences += expected
                .as_chunks::<4>()
                .0
                .iter()
                .zip(actual.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
        }
        let final_values = completion
            .into_final_values()
            .map_err(|_| Error::InvalidDriverValue("unexpected shared-tail refusal"))?;
        report.witness_errors +=
            usize::from(f32_bytes(final_values.iter().copied()) != oracle.products[6]);
    } else {
        report.witness_errors += usize::from(completion.into_final_values().is_ok());
    }
    report.witness_errors += usize::from(workspace.is_failed() || workspace.context.is_poisoned());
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
