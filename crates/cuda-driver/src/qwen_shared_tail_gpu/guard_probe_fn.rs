//! Moved out of the parent module by STRA-338: fn guard_probe, fn run.

#[allow(unused_imports)]
use super::*;

pub(super) fn guard_probe(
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
pub(super) fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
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
