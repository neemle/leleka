//! Shared-tail GPU test: per-kind compose cases, fault injection and the admission-guard probes.
//! Compares the workspace with the old per-role path and checks that short, foreign or aliasing operands are refused.

use super::{
    ComposeCase, Context, DOWN, DeviceBuffer, Error, GU, Oracle, ProjectionKinds, Report, RestoreHandle, Result,
    SharedDownKind, SharedExpertWeights, SharedExpertWorkspace, SharedGuKind, TOTAL, combine, compare, down_payload,
    f32_bytes, gu_payload, input, original, packet, read, scalar_weights, weights,
};

/// 1 when `result` is the expected refusal, else 0.
fn refused<T>(result: Result<T>, expected: Error) -> usize {
    usize::from(matches!(result, Err(error) if error == expected))
}
/// Refusals of a short or foreign activation; the number of guards that held.
fn probe_inputs(
    (context, foreign): (&Context<'_>, &Context<'_>),
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &[DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
) -> Result<usize> {
    let routes = [0.125; 10];
    let mut guards = 0;
    let short = context.allocate(10236)?;
    let result = workspace.compose(&short, weights(inputs, gu, down), &inputs[5], &routes);
    guards += refused(result, Error::InvalidQwenShape);
    let foreign_input = foreign.allocate(10240)?;
    let result = workspace.compose(&foreign_input, weights(inputs, gu, down), &inputs[5], &routes);
    guards += refused(result, Error::ContextMismatch);
    Ok(guards)
}
/// Refusals of weights of the wrong kind, size or context and of a short packet; the number of guards that held.
fn probe_weights(
    (context, foreign): (&Context<'_>, &Context<'_>),
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &[DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
) -> Result<usize> {
    let routes = [0.125; 10];
    let mut guards = 0;
    let wrong_weights = weights(inputs, SharedGuKind::Q5K, down);
    guards += refused(workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes), Error::InvalidQwenShape);
    let mut wrong_weights = weights(inputs, gu, down);
    wrong_weights.gu_kind[1] = SharedGuKind::Q5K;
    guards += refused(workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes), Error::InvalidQwenShape);
    let wrong_weights = weights(inputs, gu, SharedDownKind::Q8_0);
    guards += refused(workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes), Error::InvalidQwenShape);
    let foreign_weight = foreign.allocate(gu.weight_bytes())?;
    let mut wrong_weights = weights(inputs, gu, down);
    wrong_weights.gate = &foreign_weight;
    guards += refused(workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes), Error::ContextMismatch);
    let short_scalar = context.allocate(5118)?;
    let mut wrong_weights = weights(inputs, gu, down);
    wrong_weights.scalar = &short_scalar;
    guards += refused(workspace.compose(&inputs[0], wrong_weights, &inputs[5], &routes), Error::InvalidQwenShape);
    let short_packet = context.allocate(102396)?;
    let result = workspace.compose(&inputs[0], weights(inputs, gu, down), &short_packet, &routes);
    guards += refused(result, Error::InvalidQwenShape);
    Ok(guards)
}
/// Refusal of an activation that aliases an output of the workspace; 1 when the guard held.
fn probe_alias(
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &mut [DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
) -> Result<usize> {
    let routes = [0.125; 10];
    let owned = workspace.buffer(6)?.handle.ok_or(Error::ContextPoisoned)?;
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
    Ok(refused(workspace.compose(&*restored.buffer, w, &rest[4], &routes), Error::OutputAliasesInput))
}
pub(super) fn guard_probe(
    context: &Context<'_>,
    foreign: &Context<'_>,
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &mut [DeviceBuffer<'_>; 6],
    report: &mut Report,
) -> Result<()> {
    let kinds = (SharedGuKind::Q4K, SharedDownKind::Iq4Nl);
    let generation = workspace.generation;
    let before = read(workspace.buffer(6)?)?;
    report.guards += probe_inputs((context, foreign), workspace, inputs, kinds)?;
    report.guards += probe_weights((context, foreign), workspace, inputs, kinds)?;
    report.guards += probe_alias(workspace, inputs, kinds)?;
    report.witness_errors += usize::from(workspace.generation != generation || workspace.is_failed());
    report.witness_errors += usize::from(read(workspace.buffer(6)?)? != before);
    Ok(())
}
const ROUTES: [f32; 10] = [0.125, 0.125, 0.0, 0.0625, 0.125, 0.0625, 0.125, 0.0625, 0.125, 0.0625];
/// Allocate the six operands of a case and fill the weights and the packet.
fn case_inputs<'a>(context: &'a Context<'_>, gu: SharedGuKind, down: SharedDownKind) -> Result<[DeviceBuffer<'a>; 6]> {
    let mut inputs = [
        context.allocate(10240)?,
        context.allocate(gu.weight_bytes())?,
        context.allocate(gu.weight_bytes())?,
        context.allocate(down.weight_bytes())?,
        context.allocate(5120)?,
        context.allocate(102400)?,
    ];
    load_weights(&mut inputs, gu, down)?;
    Ok(inputs)
}
/// The two gate/up payloads, the down payload, the scalar weights and the packet.
fn load_weights(inputs: &mut [DeviceBuffer<'_>; 6], gu: SharedGuKind, down: SharedDownKind) -> Result<()> {
    inputs[1].copy_from(&gu_payload(gu, 0))?;
    inputs[2].copy_from(&gu_payload(gu, 1))?;
    inputs[3].copy_from(&down_payload(down))?;
    inputs[4].copy_from(&scalar_weights())?;
    inputs[5].copy_from(&packet())?;
    Ok(())
}
/// Poison the outputs of the workspace, then compare a compose of each row against its old product.
fn compare_rows(
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &mut [DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
    (originals, report): (&[Oracle], &mut Report),
) -> Result<()> {
    for row in [0, 1, 2, 0] {
        inputs[0].copy_from(&input(row))?;
        for output in &mut workspace.buffers[..7] {
            let output = output.as_mut().ok_or(Error::ContextPoisoned)?;
            output.copy_from(&f32_bytes(std::iter::repeat_n(f32::NAN, output.len() / 4)))?;
        }
        let case = ComposeCase { routes: &ROUTES, oracle: &originals[row] };
        compare(workspace, inputs, ProjectionKinds { gu, down }, case, report)?;
    }
    Ok(())
}
/// Corrupt one input of the case (or the routes); the routes to compose with.
fn inject_fault(
    inputs: &mut [DeviceBuffer<'_>; 6],
    kinds: (SharedGuKind, SharedDownKind),
    fault: usize,
) -> Result<[f32; 10]> {
    let mut fault_routes = ROUTES;
    match fault {
        0 | 1 | 8 => poison_activation(inputs, fault)?,
        2..=6 => poison_weights(inputs, kinds, fault)?,
        7 => fault_routes[8] = f32::INFINITY,
        _ => {
            inputs[5].copy_from(&f32_bytes(std::iter::repeat_n(f32::MAX, 25_600)))?;
            fault_routes = [1.0; 10];
        }
    }
    Ok(fault_routes)
}
/// Put a NaN, an infinity or the largest finite value into the activation.
fn poison_activation(inputs: &mut [DeviceBuffer<'_>; 6], fault: usize) -> Result<()> {
    let value = match fault {
        0 => f32::NAN,
        1 => f32::INFINITY,
        _ => f32::MAX,
    };
    inputs[0].copy_from_range(2543 * 4, &value.to_le_bytes())
}
/// Put a nonfinite scale into a weight, the scalar weights or the routed packet.
fn poison_weights(
    inputs: &mut [DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
    fault: usize,
) -> Result<()> {
    match fault {
        2 => inputs[1].copy_from_range(gu.weight_bytes() - 144, &0x7e00u16.to_le_bytes()),
        3 => inputs[2].copy_from_range(gu.weight_bytes() - 144, &0x7c00u16.to_le_bytes()),
        4 => inputs[3].copy_from_range(down.weight_bytes() - 18, &0x7c00u16.to_le_bytes()),
        5 => inputs[4].copy_from_range(5102, &0x7fc1u16.to_le_bytes()),
        _ => inputs[5].copy_from_range(102332, &f32::NAN.to_le_bytes()),
    }
}
/// The stage at which the old path refuses a fault.
fn fault_stage(fault: usize) -> &'static str {
    match fault {
        0 | 1 | 8 => "gate-quant",
        2 => "gate",
        3 => "up",
        4 => "down",
        5 => "scalar",
        6 => "routed-parts",
        7 => "route-weights",
        _ => "combined",
    }
}
/// One ordered fault: the old path refuses it at its stage and so does the workspace; a fresh whole overwrite
/// then recovers.
fn run_fault(
    context: &Context<'_>,
    workspace: &mut SharedExpertWorkspace<'_>,
    inputs: &mut [DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
    (originals, report, fault): (&[Oracle], &mut Report, usize),
) -> Result<()> {
    inputs[0].copy_from(&input(1))?;
    load_weights(inputs, gu, down)?;
    let fault_routes = inject_fault(inputs, (gu, down), fault)?;
    let oracle = original(context, inputs, gu, down, &fault_routes)?;
    report.witness_errors += usize::from(oracle.refusal.is_none());
    report.witness_errors += usize::from(oracle.refusal.map(|x| x.1) != Some(fault_stage(fault)));
    let case = ComposeCase { routes: &fault_routes, oracle: &oracle };
    compare(workspace, inputs, ProjectionKinds { gu, down }, case, report)?;
    report.faults += 1;
    // Recovery is a fresh whole overwrite, not host status repair.
    inputs[0].copy_from(&input(0))?;
    load_weights(inputs, gu, down)?;
    let case = ComposeCase { routes: &ROUTES, oracle: &originals[0] };
    compare(workspace, inputs, ProjectionKinds { gu, down }, case, report)?;
    report.resets += 1;
    Ok(())
}
/// The three independent old products of a case; all complete before the case's first candidate call, and
/// no expected product is computed from candidate data.
fn originals_of(
    context: &Context<'_>,
    inputs: &mut [DeviceBuffer<'_>; 6],
    (gu, down): (SharedGuKind, SharedDownKind),
) -> Result<Vec<Oracle>> {
    let mut originals = Vec::new();
    for row in 0..3 {
        inputs[0].copy_from(&input(row))?;
        originals.push(original(context, inputs, gu, down, &ROUTES)?);
    }
    Ok(originals)
}
/// One weight-kind case: three old products, four composes against them and, for one case, the guards and faults.
fn run_case(
    (context, foreign): (&Context<'_>, &Context<'_>),
    workspace: &mut SharedExpertWorkspace<'_>,
    report: &mut Report,
    (gu, down): (SharedGuKind, SharedDownKind),
) -> Result<()> {
    let mut inputs = case_inputs(context, gu, down)?;
    let originals = originals_of(context, &mut inputs, (gu, down))?;
    compare_rows(workspace, &mut inputs, (gu, down), (&originals, report))?;
    report.cases += 1;
    if gu == SharedGuKind::Q4K && down == SharedDownKind::Iq4Nl {
        guard_probe(context, foreign, workspace, &mut inputs, report)?;
        for fault in 0..10 {
            run_fault(context, workspace, &mut inputs, (gu, down), (&originals, report, fault))?;
        }
    }
    let mut close = Ok(());
    for owner in inputs {
        close = combine(close, owner.release());
    }
    close
}
pub(super) fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut report = Report::default();
    let mut workspace = context.shared_expert_workspace()?;
    report.witness_errors += usize::from(workspace.allocated_bytes() != TOTAL);
    for gu in GU {
        for down in DOWN {
            run_case((context, foreign), &mut workspace, &mut report, (gu, down))?;
        }
    }
    workspace.close()?;
    Ok(report)
}
