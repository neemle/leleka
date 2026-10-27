//! One changed transport boundary. Synthetic packed weights are component data;
//! this fixture mints no model, route, transaction, or cache provenance.
use super::*;
use crate::{Driver, Q5KProjectionShape, Q6KProjectionShape};
use std::panic::{AssertUnwindSafe, catch_unwind};

const ENABLE: &str = "LELEKA_STRA172_RUN_SHARED_TAIL";
const PRODUCT_WORDS: usize = 9_601;
const GU: [SharedGuKind; 4] = [
    SharedGuKind::Q4K,
    SharedGuKind::Q5K,
    SharedGuKind::Q6K,
    SharedGuKind::Iq4Xs,
];
const DOWN: [SharedDownKind; 2] = [SharedDownKind::Q8_0, SharedDownKind::Iq4Nl];

#[derive(Default, Debug)]
struct Report {
    cases: usize,
    words: usize,
    differences: usize,
    guards: usize,
    faults: usize,
    resets: usize,
    witness_errors: usize,
}
struct Oracle {
    products: Vec<Vec<u8>>,
    refusal: Option<(SharedTailRefusal, &'static str)>,
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
fn f32_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}
fn finite(bytes: &[u8]) -> bool {
    bytes.as_chunks::<4>().1.is_empty()
        && bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|b| f32::from_le_bytes(*b).is_finite())
}
fn input(row: usize) -> Vec<u8> {
    f32_bytes((0..2560usize).map(|i| match row {
        0 => ((i % 31) as f32 - 15.0) / 32.0,
        1 => ((i % 19) as f32 - 9.0) / 16.0 + (i % 3) as f32 / 128.0,
        _ => match i % 7 {
            0 => -0.0,
            1 => 0.0,
            2 => 0.000_244_140_63,
            3 => -0.000_244_140_63,
            4 => 2.0,
            5 => -2.0,
            _ => 0.5,
        },
    }))
}
fn packet() -> Vec<u8> {
    // Cancellation pairs and small addends exercise the original slot-ordered
    // DOUBLE sum; expected values come only from moe_combine_f64 below.
    f32_bytes((0..25_600usize).map(|i| {
        let column = i % 2560;
        match i / 2560 {
            0 => 8192.0 + (column % 7) as f32,
            1 => -8192.0 - (column % 7) as f32,
            2 => -0.0,
            _ => ((column % 17) as f32 - 8.0) / 128.0,
        }
    }))
}
fn scalar_weights() -> Vec<u8> {
    (0..2560usize)
        .flat_map(|i| {
            match i % 5 {
                0 => 0x8000u16,
                1 => 0x0000u16,
                2 => 0x3a00u16,
                _ => 0xba00u16,
            }
            .to_le_bytes()
        })
        .collect()
}
fn gu_payload(kind: SharedGuKind, role: usize) -> Vec<u8> {
    let block = match kind {
        SharedGuKind::Q4K => 144,
        SharedGuKind::Q5K => 176,
        SharedGuKind::Q6K => 210,
        SharedGuKind::Iq4Xs => 136,
    };
    let mut bytes = vec![0; kind.weight_bytes()];
    for (n, b) in bytes.chunks_mut(block).enumerate() {
        // All scale fields are finite FP16; code bytes are unconstrained.
        for (j, item) in b.iter_mut().enumerate() {
            *item = ((n * 13 + j * 29 + role * 47) % 256) as u8;
        }
        let put = |b: &mut [u8], offset: usize, value: u16| {
            b[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        };
        match kind {
            SharedGuKind::Q4K | SharedGuKind::Q5K => {
                put(b, 0, 0x1000);
                put(b, 2, 0x0800);
                for item in &mut b[4..16] {
                    *item &= 0x1f;
                }
            }
            SharedGuKind::Q6K => {
                for (j, item) in b[192..208].iter_mut().enumerate() {
                    *item = if j % 2 == 0 { 3 } else { (-2i8) as u8 };
                }
                put(b, 208, 0x1000);
            }
            SharedGuKind::Iq4Xs => put(b, 0, 0x1000),
        }
    }
    bytes
}
fn down_payload(kind: SharedDownKind) -> Vec<u8> {
    let block = match kind {
        SharedDownKind::Q8_0 => 34,
        SharedDownKind::Iq4Nl => 18,
    };
    let mut bytes = vec![0; kind.weight_bytes()];
    for (n, b) in bytes.chunks_mut(block).enumerate() {
        b[0..2].copy_from_slice(&0x1000u16.to_le_bytes());
        for (j, v) in b[2..].iter_mut().enumerate() {
            *v = match kind {
                SharedDownKind::Q8_0 => (((n + j * 7) % 15) as i8 - 7) as u8,
                SharedDownKind::Iq4Nl => ((n * 11 + j * 31) % 256) as u8,
            };
        }
    }
    bytes
}
fn weights<'a, 'c>(
    inputs: &'a [DeviceBuffer<'c>; 6],
    gu: SharedGuKind,
    down: SharedDownKind,
) -> SharedExpertWeights<'a, 'c> {
    SharedExpertWeights {
        gate: &inputs[1],
        up: &inputs[2],
        down: &inputs[3],
        scalar: &inputs[4],
        gu_kind: [gu; 2],
        down_kind: down,
    }
}
fn original_projection(
    context: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    gu: SharedGuKind,
) -> Result<()> {
    match gu {
        SharedGuKind::Q5K => context.q5_k_q8_1(
            weights,
            activation,
            output,
            Q5KProjectionShape {
                rows: 640,
                columns: 2560,
            },
        ),
        SharedGuKind::Q6K => context.q6_k_q8_1(
            weights,
            activation,
            output,
            Q6KProjectionShape {
                rows: 640,
                columns: 2560,
            },
        ),
        _ => context.project_q8_1(
            weights,
            activation,
            output,
            ProjectionSpec {
                kind: ProjectionKind::Dense(if gu == SharedGuKind::Q4K {
                    DenseFormat::Q4_K
                } else {
                    DenseFormat::IQ4_XS
                }),
                rows: 640,
                columns: 2560,
            },
        ),
    }
}
fn original(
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
fn compare(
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
// A duplicate handle exists only inside the admission probe. Restore it on
// ordinary return AND unwind before the real DeviceBuffer destructor can run.
struct RestoreHandle<'a, 'c> {
    buffer: &'a mut DeviceBuffer<'c>,
    saved: Option<ffi::BufferHandle>,
}
impl<'a, 'c> RestoreHandle<'a, 'c> {
    fn new(buffer: &'a mut DeviceBuffer<'c>, alias: ffi::BufferHandle) -> Self {
        let saved = buffer.handle.replace(alias);
        Self { buffer, saved }
    }
}
impl Drop for RestoreHandle<'_, '_> {
    fn drop(&mut self) {
        self.buffer.handle = self.saved;
    }
}
fn guard_probe(
    context: &Context<'_>,
    foreign: &Context<'_>,
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &mut [DeviceBuffer<'_>; 6],
    report: &mut Report,
) -> Result<()> {
    let gu = SharedGuKind::Q4K;
    let down = SharedDownKind::Iq4Nl;
    let routes = [0.125; 10];
    let generation = workspace.generation;
    let before = read(workspace.buffer(6)?)?;
    let short = context.allocate(10236)?;
    report.guards += usize::from(matches!(
        workspace.compose(&short, weights(inputs, gu, down), &inputs[5], &routes),
        Err(Error::InvalidQwenShape)
    ));
    let foreign_input = foreign.allocate(10240)?;
    report.guards += usize::from(matches!(
        workspace.compose(
            &foreign_input,
            weights(inputs, gu, down),
            &inputs[5],
            &routes
        ),
        Err(Error::ContextMismatch)
    ));
    let wrong_weights = weights(inputs, SharedGuKind::Q5K, down);
    report.guards += usize::from(matches!(
        workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes),
        Err(Error::InvalidQwenShape)
    ));
    let mut wrong_weights = weights(inputs, gu, down);
    wrong_weights.gu_kind[1] = SharedGuKind::Q5K;
    report.guards += usize::from(matches!(
        workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes),
        Err(Error::InvalidQwenShape)
    ));
    let wrong_weights = weights(inputs, gu, SharedDownKind::Q8_0);
    report.guards += usize::from(matches!(
        workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes),
        Err(Error::InvalidQwenShape)
    ));
    let foreign_weight = foreign.allocate(gu.weight_bytes())?;
    let mut wrong_weights = weights(inputs, gu, down);
    wrong_weights.gate = &foreign_weight;
    report.guards += usize::from(matches!(
        workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes),
        Err(Error::ContextMismatch)
    ));
    let short_scalar = context.allocate(5118)?;
    let mut wrong_weights = weights(inputs, gu, down);
    wrong_weights.scalar = &short_scalar;
    report.guards += usize::from(matches!(
        workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes),
        Err(Error::InvalidQwenShape)
    ));
    let short_packet = context.allocate(102396)?;
    report.guards += usize::from(matches!(
        workspace.compose(
            &inputs[0],
            weights(inputs, gu, down),
            &short_packet,
            &routes
        ),
        Err(Error::InvalidQwenShape)
    ));
    let owned = workspace.buffer(6)?.handle.ok_or(Error::ContextPoisoned)?;
    {
        let (activation, rest) = inputs.split_at_mut(1);
        let restored = RestoreHandle::new(&mut activation[0], owned);
        let w = SharedExpertWeights {
            gate: &rest[0],
            up: &rest[1],
            down: &rest[2],
            scalar: &rest[3],
            gu_kind: [gu; 2],
            down_kind: down,
        };
        report.guards += usize::from(matches!(
            workspace.compose(&*restored.buffer, w, &rest[4], &routes),
            Err(Error::OutputAliasesInput)
        ));
    }
    report.witness_errors +=
        usize::from(workspace.generation != generation || workspace.is_failed());
    report.witness_errors += usize::from(read(workspace.buffer(6)?)? != before);
    Ok(())
}
fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut report = Report::default();
    let mut workspace = context.shared_expert_workspace()?;
    report.witness_errors += usize::from(workspace.allocated_bytes() != TOTAL);
    let routes = [
        0.125, 0.125, 0.0, 0.0625, 0.125, 0.0625, 0.125, 0.0625, 0.125, 0.0625,
    ];
    for gu in GU {
        for down in DOWN {
            let mut inputs = [
                context.allocate(10240)?,
                context.allocate(gu.weight_bytes())?,
                context.allocate(gu.weight_bytes())?,
                context.allocate(down.weight_bytes())?,
                context.allocate(5120)?,
                context.allocate(102400)?,
            ];
            inputs[1].copy_from(&gu_payload(gu, 0))?;
            inputs[2].copy_from(&gu_payload(gu, 1))?;
            inputs[3].copy_from(&down_payload(down))?;
            inputs[4].copy_from(&scalar_weights())?;
            inputs[5].copy_from(&packet())?;
            let mut originals = Vec::new();
            // All three independent old paths complete before this case's first
            // candidate call. No expected product is computed from candidate data.
            for row in 0..3 {
                inputs[0].copy_from(&input(row))?;
                originals.push(original(context, &inputs, gu, down, &routes)?);
            }
            for row in [0, 1, 2, 0] {
                inputs[0].copy_from(&input(row))?;
                for output in &mut workspace.buffers[..7] {
                    let output = output.as_mut().ok_or(Error::ContextPoisoned)?;
                    output
                        .copy_from(&f32_bytes(std::iter::repeat_n(f32::NAN, output.len() / 4)))?;
                }
                compare(
                    &mut workspace,
                    &inputs,
                    gu,
                    down,
                    &routes,
                    &originals[row],
                    &mut report,
                )?;
            }
            report.cases += 1;
            if gu == SharedGuKind::Q4K && down == SharedDownKind::Iq4Nl {
                guard_probe(context, foreign, &mut workspace, &mut inputs, &mut report)?;
                for fault in 0..10 {
                    inputs[0].copy_from(&input(1))?;
                    inputs[1].copy_from(&gu_payload(gu, 0))?;
                    inputs[2].copy_from(&gu_payload(gu, 1))?;
                    inputs[3].copy_from(&down_payload(down))?;
                    inputs[4].copy_from(&scalar_weights())?;
                    inputs[5].copy_from(&packet())?;
                    let mut fault_routes = routes;
                    match fault {
                        0 | 1 => inputs[0].copy_from_range(
                            2543 * 4,
                            &if fault == 0 { f32::NAN } else { f32::INFINITY }.to_le_bytes(),
                        )?,
                        2 => inputs[1]
                            .copy_from_range(gu.weight_bytes() - 144, &0x7e00u16.to_le_bytes())?,
                        3 => inputs[2]
                            .copy_from_range(gu.weight_bytes() - 144, &0x7c00u16.to_le_bytes())?,
                        4 => inputs[3]
                            .copy_from_range(down.weight_bytes() - 18, &0x7c00u16.to_le_bytes())?,
                        5 => inputs[4].copy_from_range(5102, &0x7fc1u16.to_le_bytes())?,
                        6 => inputs[5].copy_from_range(102332, &f32::NAN.to_le_bytes())?,
                        7 => fault_routes[8] = f32::INFINITY,
                        8 => inputs[0].copy_from_range(2543 * 4, &f32::MAX.to_le_bytes())?,
                        _ => {
                            inputs[5]
                                .copy_from(&f32_bytes(std::iter::repeat_n(f32::MAX, 25_600)))?;
                            fault_routes = [1.0; 10];
                        }
                    }
                    let oracle = original(context, &inputs, gu, down, &fault_routes)?;
                    report.witness_errors += usize::from(oracle.refusal.is_none());
                    let expected_stage = match fault {
                        0 | 1 | 8 => "gate-quant",
                        2 => "gate",
                        3 => "up",
                        4 => "down",
                        5 => "scalar",
                        6 => "routed-parts",
                        7 => "route-weights",
                        _ => "combined",
                    };
                    report.witness_errors +=
                        usize::from(oracle.refusal.map(|x| x.1) != Some(expected_stage));
                    compare(
                        &mut workspace,
                        &inputs,
                        gu,
                        down,
                        &fault_routes,
                        &oracle,
                        &mut report,
                    )?;
                    report.faults += 1;
                    // Recovery is a fresh whole overwrite, not host status repair.
                    inputs[0].copy_from(&input(0))?;
                    inputs[1].copy_from(&gu_payload(gu, 0))?;
                    inputs[2].copy_from(&gu_payload(gu, 1))?;
                    inputs[3].copy_from(&down_payload(down))?;
                    inputs[4].copy_from(&scalar_weights())?;
                    inputs[5].copy_from(&packet())?;
                    compare(
                        &mut workspace,
                        &inputs,
                        gu,
                        down,
                        &routes,
                        &originals[0],
                        &mut report,
                    )?;
                    report.resets += 1;
                }
            }
            let mut close = Ok(());
            for owner in inputs {
                close = combine(close, owner.release());
            }
            close?;
        }
    }
    workspace.close()?;
    Ok(report)
}

#[test]
#[ignore = "Root-only one new queued shared-tail original-FIRST component boundary"]
fn original_first_shared_tail_all_products_status_reset_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().expect("actual CUDA driver");
    let device = driver.device(0).expect("device");
    let foreign = device.create_context(1024 * 1024).expect("foreign context");
    let tiny = device
        .create_context(TOTAL + RESERVE - 1)
        .expect("budget refusal context");
    let budget_refused = matches!(tiny.shared_expert_workspace(), Err(Error::BudgetExceeded));
    let tiny_empty = tiny.allocated_bytes() == 0;
    let tiny_close = tiny.close();
    let context = device
        .create_context(160 * 1024 * 1024)
        .expect("bounded reserved context");
    let result = catch_unwind(AssertUnwindSafe(|| run(&context, &foreign)));
    // All run-local owners, including the workspace and RAII alias guard, have
    // already closed or unwound. Attempt both context drains and destruction
    // before numerical, admission, or caught-panic assertions.
    let sync = context.synchronize();
    let foreign_sync = foreign.synchronize();
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    let close = context.close();
    let foreign_close = foreign.close();
    let report = match result {
        Ok(Ok(report)) => report,
        Ok(Err(error)) => panic!(
            "shared-tail operation: {error:?}; cleanup {sync:?}/{close:?}/{foreign_sync:?}/{foreign_close:?}; allocated {allocated}/{foreign_allocated}"
        ),
        Err(panic) => std::panic::resume_unwind(panic),
    };
    eprintln!(
        "SHARED_TAIL_COMPONENT cases={} compared_words={} different_words={} ordered_faults={} valid_resets={} admission_guards={} witness_errors={} allocated={}/{} component_only=true",
        report.cases,
        report.words,
        report.differences,
        report.faults,
        report.resets,
        report.guards + usize::from(budget_refused),
        report.witness_errors,
        allocated,
        foreign_allocated
    );
    assert!(budget_refused && tiny_empty && tiny_close.is_ok());
    assert!(sync.is_ok() && close.is_ok() && foreign_sync.is_ok() && foreign_close.is_ok());
    assert_eq!((allocated, foreign_allocated), (0, 0));
    assert_eq!(report.cases, 8);
    assert_eq!(report.words, 42 * PRODUCT_WORDS);
    assert_eq!(report.differences, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!((report.guards, report.faults, report.resets), (9, 10, 10));
}
