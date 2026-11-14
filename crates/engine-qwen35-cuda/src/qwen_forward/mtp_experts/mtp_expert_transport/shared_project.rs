//! Shared expert, packing and combine of the MTP expert transport: shared gate, up, hidden, down and scalar scaling,
//! the routed Downs packed in slot order, and the weighted combine. Entry points `compose` and `compose_observed` run
//! a whole block; the first failure stops before any later expert runs.

use super::{
    Cell, Context, DenseFormat, DeviceBuffer, Error, FF, Finite, K, N, Packed, ProjectionKind, ProjectionSpec, Rc,
    Result, Role, RoutedExpert, Transport, at, moe_driver_error, preflight, routed, validate_route, validate_values,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::FixedReference;
#[cfg(test)]
use super::ObservedOutput;
#[cfg(test)]
use super::download;

pub(super) fn shared_project(
    transport: &mut Transport<'_>,
    role: Role,
    weights: &DeviceBuffer<'_>,
    input: usize,
) -> Result<Finite> {
    let (rows, columns) = match role {
        Role::SharedGate | Role::SharedUp => (FF, N),
        Role::SharedDown => (N, FF),
        _ => return Err(Error::IdentityMismatch),
    };
    let context = transport.context;
    preflight(context, rows * 4 + columns / 32 * 36 + 4)?;
    transport.produce(role, |inputs, out| {
        context
            .project_q8_1(
                weights,
                at(inputs, input)?,
                out,
                ProjectionSpec { rows, columns, kind: ProjectionKind::Dense(DenseFormat::Q8_0) },
            )
            .map_err(moe_driver_error)
    })
}
fn shared_hidden(transport: &mut Transport<'_>, weights: [&DeviceBuffer<'_>; 4], input: usize) -> Result<usize> {
    let gate = shared_project(transport, Role::SharedGate, weights[0], input)?;
    let up = shared_project(transport, Role::SharedUp, weights[1], input)?;
    let gate_index = transport.validate(&gate, Role::SharedGate)?;
    let up_index = transport.validate(&up, Role::SharedUp)?;
    let context = transport.context;
    let result = transport.produce(Role::SharedHidden, |inputs, out| {
        context.moe_swiglu_f32(at(inputs, gate_index)?, at(inputs, up_index)?, out).map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[gate_index, up_index]);
    let hidden = result?;
    cleanup?;
    transport.validate(&hidden, Role::SharedHidden)
}
fn shared_down(transport: &mut Transport<'_>, weights: &DeviceBuffer<'_>, hidden_index: usize) -> Result<usize> {
    let result = shared_project(transport, Role::SharedDown, weights, hidden_index);
    let cleanup = transport.release(hidden_index);
    let down = result?;
    cleanup?;
    transport.validate(&down, Role::SharedDown)
}
fn shared_scaled(
    transport: &mut Transport<'_>,
    scalar_weights: &DeviceBuffer<'_>,
    input: usize,
    down: usize,
) -> Result<Finite> {
    let context = transport.context;
    let scalar = transport.produce(Role::Scalar, |inputs, out| {
        context.moe_shared_scalar_f32_bf16(at(inputs, input)?, scalar_weights, out).map_err(moe_driver_error)
    })?;
    if !(0.0..=1.0).contains(&scalar.values[0]) {
        return Err(Error::NonFinite);
    }
    let scalar_index = transport.validate(&scalar, Role::Scalar)?;
    let result = transport.produce(Role::Scaled, |inputs, out| {
        context.moe_shared_scale_f32(at(inputs, down)?, at(inputs, scalar_index)?, out).map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[down, scalar_index]);
    let scaled = result?;
    cleanup?;
    Ok(scaled)
}
pub(super) fn shared(transport: &mut Transport<'_>, weights: [&DeviceBuffer<'_>; 4], input: usize) -> Result<Finite> {
    let hidden_index = shared_hidden(transport, weights, input)?;
    let down_index = shared_down(transport, weights[2], hidden_index)?;
    shared_scaled(transport, weights[3], input, down_index)
}
impl Packed {
    pub(super) fn new(transport: &mut Transport<'_>, ids: [u32; K]) -> Result<Self> {
        for (slot, id) in ids.iter().enumerate() {
            if *id >= 512 || ids[..slot].contains(id) {
                return Err(Error::InvalidExpert);
            }
        }
        Ok(Self { index: transport.allocate(K * N * 4)?, invocation: Rc::clone(&transport.invocation), ids, next: 0 })
    }
    pub(super) fn pack(&mut self, transport: &mut Transport<'_>, down: Finite) -> Result<()> {
        if self.next >= K || !Rc::ptr_eq(&self.invocation, &transport.invocation) {
            return Err(Error::IdentityMismatch);
        }
        let index = transport.validate(&down, Role::RoutedDown(self.next, self.ids[self.next]))?;
        if index <= self.index {
            return Err(Error::IdentityMismatch);
        }
        let (destination, source) = transport.buffers.split_at_mut(index);
        let result = transport
            .context
            .pack_moe_down_f32(
                source[0].as_ref().ok_or(Error::IdentityMismatch)?,
                destination[self.index].as_mut().ok_or(Error::IdentityMismatch)?,
                self.next as u32,
            )
            .map_err(moe_driver_error);
        transport.note(&result);
        let cleanup = transport.release(index);
        result?;
        cleanup?;
        self.next += 1;
        Ok(())
    }
    /// Test-only: the packed destination is read back and recorded before the combine consumes it.
    #[cfg(test)]
    fn observe_packed(&self, transport: &mut Transport<'_>) -> Result<()> {
        if transport.observations.is_some() {
            let result = download(transport.buffer(self.index)?, K * N);
            transport.note(&result);
            transport.observe(Role::Packed, &result?)?;
        }
        Ok(())
    }
    pub(super) fn combine(&self, transport: &mut Transport<'_>, weights: usize, shared: &Finite) -> Result<Finite> {
        if self.next != K || !Rc::ptr_eq(&self.invocation, &transport.invocation) {
            return Err(Error::IdentityMismatch);
        }
        let shared = transport.validate(shared, Role::Scaled)?;
        #[cfg(test)]
        self.observe_packed(transport)?;
        let context = transport.context;
        transport.produce(Role::Combined, |inputs, out| {
            context
                .moe_combine_f64(at(inputs, self.index)?, at(inputs, weights)?, at(inputs, shared)?, out)
                .map_err(moe_driver_error)
        })
    }
}
/// The routed expert bank and the four shared-expert weight buffers one MTP expert block reads.
#[derive(Clone, Copy)]
pub(in super::super) struct ExpertWeights<'a, 'ctx> {
    pub(in super::super) bank: &'a DeviceBuffer<'ctx>,
    pub(in super::super) shared: [&'a DeviceBuffer<'ctx>; 4],
}

/// The routed experts a token selected and the routing weights that scale their outputs.
#[derive(Clone, Copy)]
pub(in super::super) struct SelectedRoute {
    pub(in super::super) ids: [u32; K],
    pub(in super::super) weights: [f32; K],
}

pub(in super::super) fn compose(
    context: &Context<'_>,
    expert_weights: ExpertWeights<'_, '_>,
    mixed: &[f32],
    route: SelectedRoute,
    failed: Rc<Cell<bool>>,
) -> Result<Box<[f32]>> {
    validate_values(mixed, N)?;
    let signed = route.ids.map(|id| i32::try_from(id).unwrap_or(-1));
    validate_route(signed, &route.weights)?;
    let mut transport = Transport::new(context, failed)?;
    let result = compose_inner(&mut transport, expert_weights, mixed, route);
    transport.finish(result)
}
/// Every routed expert's Down, packed in slot order; the first failure stops before any later expert runs.
fn pack_routed(
    transport: &mut Transport<'_>,
    bank: &DeviceBuffer<'_>,
    ids: [u32; K],
    packed: &mut Packed,
    (q, scales): (usize, usize),
) -> Result<()> {
    for (slot, expert) in ids.into_iter().enumerate() {
        let down = routed(transport, bank, RoutedExpert { slot, expert }, q, scales)?;
        packed.pack(transport, down)?;
    }
    Ok(())
}
pub(super) fn compose_inner(
    transport: &mut Transport<'_>,
    expert_weights: ExpertWeights<'_, '_>,
    mixed: &[f32],
    route: SelectedRoute,
) -> Result<Box<[f32]>> {
    let ExpertWeights { bank, shared: shared_weights } = expert_weights;
    let SelectedRoute { ids, weights } = route;
    let input = transport.upload(mixed)?;
    let mut packed = Packed::new(transport, ids)?;
    let (q, scales) = transport.quantize(input, false)?;
    pack_routed(transport, bank, ids, &mut packed, (q, scales))?;
    transport.release_all(&[q, scales])?;
    let scaled = shared(transport, shared_weights, input)?;
    let route_weights = transport.upload(&weights)?;
    let combined = packed.combine(transport, route_weights, &scaled)?;
    transport.validate(&combined, Role::Combined)?;
    Ok(combined.values)
}
#[cfg(test)]
pub(super) fn compose_observed(
    context: &Context<'_>,
    expert_weights: ExpertWeights<'_, '_>,
    mixed: &[f32],
    route: SelectedRoute,
    failed: Rc<Cell<bool>>,
) -> Result<ObservedOutput> {
    validate_values(mixed, N)?;
    validate_route(route.ids.map(|id| i32::try_from(id).unwrap_or(-1)), &route.weights)?;
    let mut transport = Transport::new(context, failed)?;
    transport.observations = Some(Vec::new());
    let result = compose_inner(&mut transport, expert_weights, mixed, route);
    let observations = transport.observations.take().ok_or(Error::IdentityMismatch)?;
    let values = transport.finish(result)?;
    Ok((values, observations))
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in super::super) fn fixed_reference(
    context: &Context<'_>,
    expert_weights: ExpertWeights<'_, '_>,
    mixed: &[f32],
    route: SelectedRoute,
) -> Result<FixedReference> {
    let failed = Rc::new(Cell::new(false));
    let (output, observed) = compose_observed(context, expert_weights, mixed, route, failed)?;
    Ok((output, observed.into_iter().map(|(role, values)| (format!("{role:?}"), values)).collect()))
}
