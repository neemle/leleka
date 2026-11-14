//! Expert math of the fixed workspace transport: routed hidden and Down per expert, the shared expert (gate, up,
//! scaled by its scalar), the packed routed Downs and the final combine in router slot order. Also releases every
//! leased buffer when a transport drops; the first failure stops before any later expert runs.

use super::{
    CHARGES, Cell, DenseFormat, DeviceBuffer, Error, ExpertInputs, FF, Finite, FixedBuffers, K, N, Packed,
    ProjectionKind, ProjectionSpec, QuantizedIndices, Rc, Result, Role, RouteSlot, Slot, Transport, moe_driver_error,
    preflight, validate_route, validate_values,
};
#[cfg(test)]
use super::download;

impl Drop for Transport<'_, '_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub(super) fn at<'a, 'ctx>(buffers: &'a [Option<DeviceBuffer<'ctx>>], index: usize) -> Result<&'a DeviceBuffer<'ctx>> {
    buffers.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)
}
fn routed_hidden(
    transport: &mut Transport<'_, '_>,
    bank: &DeviceBuffer<'_>,
    (slot, expert): (usize, u32),
    (q, scales): (usize, usize),
) -> Result<usize> {
    let context = transport.context;
    let gateup = transport.produce(Role::RoutedGu(slot, expert), |inputs, out| {
        let input = leleka_cuda_driver::MtpQuantizedInput { values: at(inputs, q)?, scales: at(inputs, scales)? };
        context
            .mtp_s2_gate_up_full(leleka_cuda_driver::MtpS2SelectedExpert { bank, expert }, input, out)
            .map_err(moe_driver_error)
    })?;
    let gateup_index = transport.validate(&gateup, Role::RoutedGu(slot, expert))?;
    let hidden = transport.produce(Role::RoutedHidden(slot, expert), |inputs, out| {
        context.mtp_swiglu_640(at(inputs, gateup_index)?, out).map_err(moe_driver_error)
    })?;
    transport.release(gateup_index)?;
    transport.validate(&hidden, Role::RoutedHidden(slot, expert))
}
fn routed_down(
    transport: &mut Transport<'_, '_>,
    bank: &DeviceBuffer<'_>,
    (slot, expert): (usize, u32),
    hidden_index: usize,
) -> Result<Finite> {
    let context = transport.context;
    let (q, scales) = transport.quantize(hidden_index, true)?;
    transport.release(hidden_index)?;
    let result = transport.produce(Role::RoutedDown(slot, expert), |inputs, out| {
        let input = leleka_cuda_driver::MtpQuantizedInput { values: at(inputs, q)?, scales: at(inputs, scales)? };
        context
            .mtp_s2_down_full(leleka_cuda_driver::MtpS2SelectedExpert { bank, expert }, input, out)
            .map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[q, scales]);
    let output = result?;
    cleanup?;
    Ok(output)
}
pub(super) fn routed(
    transport: &mut Transport<'_, '_>,
    bank: &DeviceBuffer<'_>,
    pick: RouteSlot,
    quantized: QuantizedIndices,
) -> Result<Finite> {
    let RouteSlot { slot, expert } = pick;
    if slot >= K || expert >= 512 {
        return Err(Error::InvalidExpert);
    }
    let hidden_index = routed_hidden(transport, bank, (slot, expert), (quantized.values, quantized.scales))?;
    routed_down(transport, bank, (slot, expert), hidden_index)
}
pub(super) fn shared_project(
    transport: &mut Transport<'_, '_>,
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
fn shared_hidden(transport: &mut Transport<'_, '_>, weights: [&DeviceBuffer<'_>; 4], input: usize) -> Result<usize> {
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
fn shared_down(transport: &mut Transport<'_, '_>, weights: &DeviceBuffer<'_>, hidden_index: usize) -> Result<usize> {
    let result = shared_project(transport, Role::SharedDown, weights, hidden_index);
    let cleanup = transport.release(hidden_index);
    let down = result?;
    cleanup?;
    transport.validate(&down, Role::SharedDown)
}
fn shared_scaled(
    transport: &mut Transport<'_, '_>,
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
pub(super) fn shared(
    transport: &mut Transport<'_, '_>,
    weights: [&DeviceBuffer<'_>; 4],
    input: usize,
) -> Result<Finite> {
    let hidden_index = shared_hidden(transport, weights, input)?;
    let down_index = shared_down(transport, weights[2], hidden_index)?;
    shared_scaled(transport, weights[3], input, down_index)
}
impl Packed {
    pub(super) fn new(transport: &mut Transport<'_, '_>, ids: [u32; K]) -> Result<Self> {
        for (slot, id) in ids.iter().enumerate() {
            if *id >= 512 || ids[..slot].contains(id) {
                return Err(Error::InvalidExpert);
            }
        }
        Ok(Self {
            index: transport.allocate(Slot::Packet)?,
            invocation: Rc::clone(&transport.invocation),
            ids,
            next: 0,
        })
    }
    pub(super) fn pack(&mut self, transport: &mut Transport<'_, '_>, down: Finite) -> Result<()> {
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
    fn observe_packed(&self, transport: &mut Transport<'_, '_>) -> Result<()> {
        if transport.observations.is_some() {
            let result = download(transport.buffer(self.index)?, K * N);
            transport.note(&result);
            transport.observe(Role::Packed, &result?)?;
        }
        Ok(())
    }
    pub(super) fn combine(&self, transport: &mut Transport<'_, '_>, weights: usize, shared: &Finite) -> Result<Finite> {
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
pub(super) fn compose(
    storage: &mut FixedBuffers<'_>,
    inputs: ExpertInputs<'_, '_, '_>,
    failed: Rc<Cell<bool>>,
) -> Result<Box<[f32]>> {
    validate_values(inputs.mixed, N)?;
    validate_route(inputs.ids.map(|id| i32::try_from(id).unwrap_or(-1)), &inputs.weights)?;
    let mut transport = Transport::new(storage, failed)?;
    let result = compose_inner(&mut transport, inputs);
    transport.finish(result)
}
/// Every routed expert's Down, packed in slot order; the first failure stops before any later expert runs.
fn pack_routed(
    transport: &mut Transport<'_, '_>,
    bank: &DeviceBuffer<'_>,
    ids: [u32; K],
    packed: &mut Packed,
    (q, scales): (usize, usize),
) -> Result<()> {
    for (slot, expert) in ids.into_iter().enumerate() {
        let down = routed(transport, bank, RouteSlot { slot, expert }, QuantizedIndices { values: q, scales })?;
        packed.pack(transport, down)?;
    }
    Ok(())
}
pub(super) fn compose_inner(transport: &mut Transport<'_, '_>, inputs: ExpertInputs<'_, '_, '_>) -> Result<Box<[f32]>> {
    let ExpertInputs { bank, shared: shared_weights, mixed, ids, weights } = inputs;
    let input = transport.upload(mixed, Slot::Input)?;
    let mut packed = Packed::new(transport, ids)?;
    let (q, scales) = transport.quantize(input, false)?;
    pack_routed(transport, bank, ids, &mut packed, (q, scales))?;
    transport.release_all(&[q, scales])?;
    let scaled = shared(transport, shared_weights, input)?;
    let route_weights = transport.upload(&weights, Slot::Weights)?;
    let combined = packed.combine(transport, route_weights, &scaled)?;
    transport.validate(&combined, Role::Combined)?;
    Ok(combined.values)
}
impl Slot {
    pub(super) fn bytes(self) -> usize {
        CHARGES[self as usize]
    }
}
